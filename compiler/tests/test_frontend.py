"""Semantic frontend checks independent of dependence analysis and emission."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.analysis import build_execution_plan
from compiler.frontend import lower_file
from compiler.frontend.lowering import _Lowerer, _parse_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    CompilationError,
    FileLine,
    If,
    InlinedThroughCall,
    Literal,
    Loop,
    Reference,
    ScalarType,
    Size,
    Unary,
)
from compiler.tests.frontend_support import (
    lower_entry,
    lower_source,
    write_entry,
    write_example,
)
from compiler.tests.ir_support import narrow
from compiler.tests.source_paths import STENCILS


def declare_array_and_size(intent: str, local: str = "") -> str:
    return dedent(f"""\
        real(knd), intent({intent}) :: a(:)
        integer, intent(in) :: n
        {local}""").rstrip()


OUTPUT_AND_SIZE = declare_array_and_size("out")


def test_signature_order_and_case_insensitive_names(tmp_path: Path) -> None:
    path = write_example(
        tmp_path,
        write_entry(
            dedent("""\
                integer, intent(in) :: N
                real(knd), intent(out) :: A(:)
                integer :: I"""),
            dedent("""\
                do i = 1, n
                 a(I) = 3.0_knd
                end do"""),
            "A,N",
        ),
    )
    function = lower_file(path, "ENTRY")
    assert [symbol.name for symbol in function.parameters] == ["A", "N"]
    assert function.module == "example"
    assert [symbol.id for symbol in function.symbols] == list(
        range(len(function.symbols))
    )
    loop = function.body.statements[0]
    assert isinstance(loop, Loop)
    assignment = loop.body.statements[0]
    assert isinstance(assignment, Assignment)
    assert assignment.target.symbol is function.parameters[0]
    assert assignment.location.file_line.path == str(path)
    assert assignment.location.file_line.line == 10
    with pytest.raises(FrozenInstanceError):
        function.name = "changed"  # type: ignore[misc]


def test_repeated_inline_calls_have_distinct_locals_and_shared_actuals(
    tmp_path: Path,
) -> None:
    path = write_example(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(out, inp, n)
            real(knd), intent(inout) :: out(:)
            real(knd), intent(in) :: inp(:)
            integer, intent(in) :: n
            integer :: i
            real(knd) :: t
            do i = 1, n
             t = inp(i) + 1.0_knd
             out(i) = t
            end do
            end subroutine helper
            ! kernel
            subroutine entry(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            integer :: i
            call helper(a,a,n)
            call HELPER(a,a,N)
            end subroutine entry"""),
    )
    function = lower_file(path, "entry")
    first, second = function.body.statements
    assert isinstance(first, Loop)
    assert isinstance(second, Loop)
    assert first.iterator != second.iterator
    assert len({symbol.id for symbol in function.symbols}) == len(
        function.symbols
    )
    first_t, first_out = first.body.statements
    second_t = second.body.statements[0]
    assert isinstance(first_t, Assignment)
    assert isinstance(second_t, Assignment)
    assert first_t.target.symbol != second_t.target.symbol
    assert isinstance(first_t.value, Binary)
    assert isinstance(first_t.value.left, ArrayAccess)
    assert (
        first_t.value.left.symbol is narrow(first_out, Assignment).target.symbol
    )
    (first_call,) = first_t.location.inlined_through_chain
    assert first_call.caller == "entry"
    assert first_call.callee == "helper"
    assert (
        first_t.location.inlined_through_chain
        != second_t.location.inlined_through_chain
    )


@pytest.mark.parametrize("offset", [0, -1, 1])
def test_inlined_array_aliases_participate_in_dependence_analysis(
    tmp_path: Path, offset: int
) -> None:
    subscript = "i" if offset == 0 else f"i{offset:+}"
    path = write_example(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine helper(out,inp,n)
            real(knd), intent(inout) :: out(:)
            real(knd), intent(in) :: inp(:)
            integer, intent(in) :: n
            integer :: i
            do i=2,n-1
             out(i)=inp({subscript})+1.0_knd
            enddo
            end subroutine helper
            ! kernel
            subroutine entry(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            call helper(a,a,n)
            end subroutine entry"""),
    )
    function = lower_file(path, "entry")
    if offset == 0:
        plan = build_execution_plan(function)
        assert len(plan.regions) == 1
        target, value = (
            plan.regions[0].assignments[0].target,
            plan.regions[0].assignments[0].value,
        )
        assert isinstance(value, Binary)
        assert isinstance(value.left, ArrayAccess)
        assert value.left.symbol is target.symbol
        return
    with pytest.raises(CompilationError, match="RAW|WAR") as failure:
        build_execution_plan(function)
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain
    assert "helper" in str(failure.value)
    assert "inlined through entry at" in str(failure.value)
    assert "witness" in str(failure.value)


def test_ordered_host_assignments_and_loops(tmp_path: Path) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            integer :: i
            real(knd) :: t"""),
        dedent("""\
            do i=1,n
             a(i)=1.0_knd
            enddo
            t=2.0_knd
            do i=1,n
             a(i)=a(i)*t
            enddo
            t=3.0_knd"""),
    )
    assert [type(node) for node in function.body.statements] == [
        Loop,
        Assignment,
        Loop,
        Assignment,
    ]


def test_size_dimensions_parentheses_and_literal_normalization(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            real(knd), intent(out), dimension(:,:) :: a
            integer, intent(in) :: n
            integer :: i,j"""),
        dedent("""\
            j = size(a,2)
            do i=1,size(a,1),+1
             a(i,j)= (-(1.0d0 + 2.0_knd)) / (+3.0_knd)
            enddo"""),
    )
    assignment, loop = function.body.statements
    assert isinstance(assignment, Assignment)
    assert isinstance(assignment.value, Size)
    assert assignment.value.dimension == 2
    assert isinstance(loop, Loop)
    assert isinstance(loop.upper, Size)
    value = narrow(loop.body.statements[0], Assignment).value
    assert isinstance(value, Binary)
    assert value.operator == "/"
    assert isinstance(value.left, Unary)
    assert isinstance(value.left.operand, Binary)
    assert value.left.operand.left == Literal("1.0e0", ScalarType.REAL)


def test_unit_stride_and_comments_inside_loop(tmp_path: Path) -> None:
    function = lower_entry(
        tmp_path,
        declare_array_and_size("out", "integer :: i"),
        dedent("""\
            ! before loop
            do i=1,n,1
            ! inside loop
             a(i)=1.0_knd
            ! after assignment
            enddo"""),
    )
    assert isinstance(function.body.statements[0], Loop)
    assert len(function.body.statements[0].body.statements) == 1


def test_comment_before_if_keeps_original_branch_header(tmp_path: Path) -> None:
    source = dedent("""\
        module comment_case
        contains
        subroutine step(a,n)
        real(8),intent(inout)::a(:)
        integer,intent(in)::n
        integer::i
        do i=1,n
        ! Original branch explanation.
        if (a(i)>0) then
          a(i)=a(i)*2
        else
          a(i)=0
        endif
        enddo
        end subroutine
        end module
        """)
    (tmp_path / "comment_case.f90").write_text(source)
    function = lower_file(tmp_path / "comment_case.f90", "comment_case::step")
    loop = narrow(function.body.statements[0], Loop)
    assert isinstance(loop.body.statements[0], If)


def test_real_literal_precision_is_preserved(tmp_path: Path) -> None:
    function = lower_entry(
        tmp_path,
        OUTPUT_AND_SIZE,
        dedent("""\
            a(1)=0.1
            a(2)=0.1e0
            a(3)=0.1d0
            a(4)=0.1_knd
            a(5)=(0.1+0.2)*0.3_knd"""),
    )
    literals = [
        narrow(narrow(statement, Assignment).value, Literal)
        for statement in function.body.statements[:4]
    ]
    assert [value.dtype for value in literals] == [
        ScalarType.REAL32,
        ScalarType.REAL32,
        ScalarType.REAL,
        ScalarType.REAL,
    ]
    expression = narrow(function.body.statements[4], Assignment).value
    assert isinstance(expression, Binary)
    assert isinstance(expression.left, Binary)
    assert narrow(expression.left.left, Literal).dtype == ScalarType.REAL32
    assert narrow(expression.left.right, Literal).dtype == ScalarType.REAL32
    assert narrow(expression.right, Literal).dtype == ScalarType.REAL


class Unsupported(NamedTuple):
    """The lines of an entry that lowering rejects, and its diagnostic."""

    # The declarations of the entry `entry(a,n)`.
    specification: str

    # The statements of the entry.
    execution: str

    # A part of the diagnostic, as a regular expression.
    message: str


UNSUPPORTED = [
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(inout) :: n"""),
        "",
        "writable scalar",
    ),
    Unsupported(
        dedent("""\
            real(knd), pointer, intent(out) :: a(:)
            integer, intent(in) :: n"""),
        "",
        "POINTER",
    ),
    Unsupported(
        declare_array_and_size("out", "real(knd) :: b(:)"),
        "",
        "local arrays",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(0:)
            integer, intent(in) :: n"""),
        "",
        "assumed shape",
    ),
    Unsupported(
        declare_array_and_size("out", "real(knd), save :: b"),
        "",
        "SAVE",
    ),
    Unsupported(
        declare_array_and_size("out", "real(knd) :: b=1.0_knd"),
        "",
        "initialized",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=2.0_knd**n",
        "INTEGER constant exponent",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=2_knd",
        "integer literal kinds",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=a(1:2)",
        "scalar assignment requires a scalar expression",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=size(a,1.0)",
        "dimension must be INTEGER",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=size(a,2)",
        "outside rank",
    ),
    Unsupported(
        OUTPUT_AND_SIZE,
        "a(1)=missing",
        "undeclared",
    ),
    Unsupported(
        declare_array_and_size("in"),
        "a(1)=1.0_knd",
        "cannot write INTENT",
    ),
    Unsupported(
        declare_array_and_size("out", "integer :: i"),
        dedent("""\
            do i=1,n
             i=2
            enddo"""),
        "active loop iterator",
    ),
]


@pytest.mark.parametrize(("specification", "execution", "message"), UNSUPPORTED)
def test_unsupported_constructs_have_source_locations(
    tmp_path: Path, specification: str, execution: str, message: str
) -> None:
    path = write_example(tmp_path, write_entry(specification, execution))
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.path == str(path)
    assert failure.value.location.file_line.line > 1


@pytest.mark.parametrize(
    ("arguments", "message", "intent"),
    [
        *[
            pytest.param(arguments, message, "out", id=f"{arguments}-{message}")
            for arguments, message in [
                ("a(:),n", "whole variables"),
                ("a,n+1", "whole variables"),
                ("a,b=n", "duplicate argument b in call to helper"),
                ("X=a,n", "unknown keyword X in call to helper"),
                ("a,n,n,b=a", "too many arguments in call to helper"),
                ("n,n", "type or rank mismatch"),
                ("a", "wrong number"),
            ]
        ],
        pytest.param(
            "a,n",
            "read-only variable",
            "in",
            id="readonly_actual_cannot_be_passed_to_writable_dummy_argument",
        ),
    ],
)
def test_call_argument_contract(
    tmp_path: Path, arguments: str, message: str, intent: str
) -> None:
    path = write_example(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real(knd), intent(out) :: b(:)
            integer, intent(in) :: n
            end subroutine
            """)
        + write_entry(
            declare_array_and_size(intent),
            f"call helper({arguments})",
        ),
    )
    with pytest.raises(CompilationError, match=message):
        lower_file(path, "entry")


class HelperErrorLines(NamedTuple):
    helper: int
    entry: int


@pytest.mark.parametrize(
    ("intent", "routines", "message", "lines"),
    [
        pytest.param(
            "inout",
            dedent("""\
                ! kernel
                subroutine helper(b,n)
                real(knd), intent(in) :: b(:)
                integer, intent(in) :: n
                b(1)=1.0_knd
                end subroutine
                {entry}"""),
            "cannot write INTENT",
            HelperErrorLines(helper=9, entry=14),
            id="readonly_dummy_argument_cannot_be_written_through_actual",
        ),
        pytest.param(
            "out",
            dedent("""\
                {entry}
                ! kernel
                subroutine helper(b,n)
                real(knd), intent(out) :: b(:)
                integer, intent(in) :: n
                call entry(b,n)
                end subroutine helper"""),
            "recursive kernel call",
            HelperErrorLines(helper=14, entry=8),
            id="recursive_inline_cycle",
        ),
        pytest.param(
            "out",
            dedent("""\
                ! kernel
                subroutine helper(a,n)
                real(knd), intent(out) :: a(:)
                integer, intent(inout) :: n
                end subroutine
                {entry}"""),
            "writable scalar",
            HelperErrorLines(helper=8, entry=13),
            id="unsupported_called_declaration_has_inlined_through_chain",
        ),
        pytest.param(
            "in",
            dedent("""\
                ! kernel
                subroutine helper(b,n)
                real(knd) :: b(:)
                integer :: n
                b(1)=1.0_knd
                end subroutine
                {entry}"""),
            "cannot write INTENT",
            HelperErrorLines(helper=9, entry=14),
            id="helper_without_intent_cannot_write_through_readonly_actual",
        ),
    ],
)
def test_helper_error_has_inlined_through_chain(
    tmp_path: Path,
    intent: str,
    routines: str,
    message: str,
    lines: HelperErrorLines,
) -> None:
    entry = write_entry(
        declare_array_and_size(intent),
        "call helper(a,n)",
    )
    path = write_example(tmp_path, routines.format(entry=entry))
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert (
        f"{path}:{lines.helper} (inlined through entry at "
        f"{path}:{lines.entry} -> helper)" in str(failure.value)
    )
    location = failure.value.location
    assert location is not None
    assert location.file_line == FileLine(str(path), lines.helper)
    assert location.inlined_through_chain == (
        InlinedThroughCall("entry", FileLine(str(path), lines.entry), "helper"),
    )


def test_unused_unsupported_routine_does_not_change_entry(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        OUTPUT_AND_SIZE,
        "a(1)=1.0_knd",
        helpers=dedent("""\
            ! kernel
            subroutine unused(a)
            logical, intent(out) :: a
            a=.true.
            end subroutine
            """),
    )
    assert len(function.body.statements) == 1


def test_helper_initializer_error_names_declaration_and_call(
    tmp_path: Path,
) -> None:
    path = write_example(
        tmp_path,
        dedent("""\
            subroutine entry()
              call helper()
            end subroutine
            subroutine helper()
              real(8), parameter :: h = missing
            end subroutine"""),
    )

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert str(failure.value) == (
        f"{path}:9 (inlined through entry at {path}:6 -> helper): "
        "unknown or undeclared variable missing"
    )


def test_internal_helper_without_host_names_header_and_call(
    tmp_path: Path,
) -> None:
    path = write_example(
        tmp_path,
        dedent("""\
            subroutine entry()
              call helper()
            contains
              subroutine helper()
              end subroutine
            end subroutine"""),
    )

    lowerer = _Lowerer(path)
    lowerer.discover(_parse_file(path))
    helper = lowerer.get_routine(("example", "entry::helper"))
    call_line = path.read_text().splitlines().index("  call helper()") + 1
    call = InlinedThroughCall("entry", FileLine(str(path), call_line), "helper")

    # Lower the helper directly because lowering entry keeps its host active.
    with pytest.raises(CompilationError) as failure:
        lowerer.lower_routine_body(
            helper,
            dummy_argument_bindings={},
            ancestors=("example::entry",),
            inlined_through_chain=(call,),
            active_iterators=frozenset(),
        )

    assert str(failure.value) == (
        f"{path}:8 (inlined through entry at {path}:{call_line} -> helper): "
        "internal helper requires its lexical host activation"
    )


def test_entry_calls_helper_without_arguments(tmp_path: Path) -> None:
    assert (
        lower_entry(
            tmp_path,
            OUTPUT_AND_SIZE,
            "call helper",
            helpers=dedent("""\
            subroutine helper
            end subroutine
            """),
        ).name
        == "entry"
    )


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_repository_stencils_lower_to_four_ordered_loop_regions(
    component: str,
) -> None:
    entry = f"CD{component.upper()}"
    function = lower_file(STENCILS[entry], entry)
    assert (
        sum(
            isinstance(statement, Loop)
            for statement in function.body.statements
        )
        == 4
    )
    for statement in function.body.statements:
        if isinstance(statement, Loop):
            assert statement.location.inlined_through_chain
        else:
            assert isinstance(narrow(statement, Assignment).target, Reference)


@pytest.mark.parametrize("rank", [1, 3, 4, 8])
@pytest.mark.parametrize(
    ("declaration", "dtype"),
    [
        ("integer", ScalarType.INTEGER),
        ("real(knd)", ScalarType.REAL),
        ("real", ScalarType.REAL32),
    ],
)
def test_assumed_shape_arrays_support_declared_ranks(
    tmp_path: Path, rank: int, declaration: str, dtype: ScalarType
) -> None:
    shape = ",".join(":" for _ in range(rank))
    indices = ",".join(
        "i" if dimension == 0 else "1" for dimension in range(rank)
    )
    function = lower_entry(
        tmp_path,
        dedent(f"""\
            {declaration}, intent(out) :: a({shape})
            integer, intent(in) :: n
            integer :: i"""),
        dedent(f"""\
            do i=1,n
             a({indices})=i
            enddo"""),
    )
    array = function.parameters[0]
    assert array.rank == rank
    assert array.dtype == dtype
    loop = narrow(function.body.statements[0], Loop)
    target = narrow(loop.body.statements[0], Assignment).target
    assert isinstance(target, ArrayAccess)
    assert len(target.indices) == rank
    assert target.symbol is array


@pytest.mark.parametrize(
    ("written", "operator"),
    [
        (".eq.", "=="),
        (".NE.", "/="),
        (".lt.", "<"),
        (".le.", "<="),
        (".gt.", ">"),
        (".ge.", ">="),
        (">=", ">="),
    ],
)
def test_comparisons_have_one_spelling_in_ir(
    tmp_path: Path, written: str, operator: str
) -> None:
    branch = lower_entry(
        tmp_path, OUTPUT_AND_SIZE, f"if (n {written} 2) a(1)=1.0_knd"
    ).body.statements[0]
    assert isinstance(branch, If)
    assert isinstance(branch.condition, Binary)
    assert branch.condition.operator == operator


@pytest.mark.parametrize(
    "stride", ["2", "-2", "+3", "n", "n+1", "size(a,1)", "n-n"]
)
def test_integer_strides_are_preserved_as_typed_expressions(
    tmp_path: Path, stride: str
) -> None:
    loop = lower_entry(
        tmp_path,
        declare_array_and_size("out", "integer :: i"),
        dedent(f"""\
            do i=1,n,{stride}
             a(i)=1.0_knd
            enddo"""),
    ).body.statements[0]
    assert isinstance(loop, Loop)
    assert isinstance(loop.step, (Literal, Unary, Reference, Binary, Size))
    if stride == "-2":
        assert loop.step == Unary("-", Literal("2", ScalarType.INTEGER))
    elif stride == "n":
        assert isinstance(loop.step, Reference)
        assert loop.step.symbol.name == "n"


@pytest.mark.parametrize(
    ("stride", "message"),
    [
        pytest.param("0", "stride must not be zero", id="0-must not be zero"),
        ("-0", "must not be zero"),
        ("+0", "must not be zero"),
        ("2-2", "must not be zero"),
        ("-(3*2-6)", "must not be zero"),
        ("t", "INTEGER expressions"),
    ],
)
def test_invalid_loop_strides_have_source_locations(
    tmp_path: Path, stride: str, message: str
) -> None:
    path = write_example(
        tmp_path,
        write_entry(
            dedent("""\
                real(knd), intent(out) :: a(:)
                integer, intent(in) :: n
                integer :: i
                real(knd) :: t"""),
            dedent(f"""\
                do i=1,n,{stride}
                 a(i)=1.0_knd
                enddo"""),
        ),
    )
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    lines = path.read_text().splitlines()
    assert failure.value.location.file_line == FileLine(
        str(path), lines.index(f"do i=1,n,{stride}") + 1
    )


def test_target_attribute_does_not_change_storage_identity(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            integer, target, intent(in) :: n
            real(knd), target, contiguous, intent(inout) :: a(:)
            integer :: i"""),
        dedent("""\
            do i=1,n
             a(i)=a(i)+1.0_knd
            enddo"""),
    )
    loop = narrow(function.body.statements[0], Loop)
    assignment = narrow(loop.body.statements[0], Assignment)
    assert assignment.target.symbol is function.parameters[0]
    value = narrow(assignment.value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is assignment.target.symbol


@pytest.mark.parametrize(
    ("declaration", "dtype"),
    [
        ("integer", ScalarType.INTEGER),
        ("real", ScalarType.REAL32),
        ("real(knd)", ScalarType.REAL),
    ],
)
def test_omitted_scalar_intent_is_readonly_value_input(
    tmp_path: Path, declaration: str, dtype: ScalarType
) -> None:
    function = lower_entry(
        tmp_path,
        dedent(f"""\
            real(knd), intent(out) :: a(:)
            {declaration} :: n
            integer :: i"""),
        dedent("""\
            do i=1,size(a,1)
             a(i)=n
            enddo"""),
    )
    assert function.parameters[1].dtype == dtype
    assert function.parameters[1].intent == "in"
    path = write_example(
        tmp_path,
        write_entry(
            dedent(f"""\
                real(knd), intent(out) :: a(:)
                {declaration} :: n"""),
            "n=1",
        ),
    )
    with pytest.raises(CompilationError, match="cannot write INTENT"):
        lower_file(path, "entry")


def test_omitted_array_intent_conservatively_preserves_input_and_output(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            integer :: n
            real :: a(:)
            integer :: i"""),
        dedent("""\
            do i=1,n
             a(i)=a(i)+0.5
            enddo"""),
    )
    assert function.parameters[0].intent == "inout"
    assert function.parameters[0].dtype == ScalarType.REAL32
    assert function.parameters[1].intent == "in"


def test_default_real_local_and_dummy_types_survive_inlining(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            real :: a(:)
            integer :: n"""),
        "call helper(a,n)",
        helpers=dedent("""\
            ! kernel
            subroutine helper(b,n)
            real :: b(:), t
            integer :: n, i
            do i=1,n
             t=b(i)+0.1
             b(i)=t*2.0
            enddo
            end subroutine
            """),
    )
    loop = narrow(function.body.statements[0], Loop)
    assignment = narrow(loop.body.statements[0], Assignment)
    temporary = assignment.target.symbol
    assert temporary.dtype == ScalarType.REAL32
    assert not temporary.parameter
    value = narrow(assignment.value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is function.parameters[0]


@pytest.mark.parametrize("rank", [1, 2, 4, 8])
def test_size_without_dimension_lowers_to_total_extent_product(
    tmp_path: Path, rank: int
) -> None:
    shape = ",".join(":" for _ in range(rank))
    function = lower_entry(
        tmp_path,
        dedent(f"""\
            integer :: a({shape}), n
            integer :: count"""),
        "count=size(a)",
    )
    value = narrow(function.body.statements[0], Assignment).value
    dimensions = []
    while isinstance(value, Binary):
        assert value.operator == "*"
        assert isinstance(value.right, Size)
        dimensions.append(value.right.dimension)
        assert value.right.symbol is function.parameters[0]
        value = value.left
    assert isinstance(value, Size)
    dimensions.append(value.dimension)
    assert dimensions[::-1] == list(range(1, rank + 1))


def test_readonly_actual_can_be_passed_to_readonly_helper_without_intent(
    tmp_path: Path,
) -> None:
    function = lower_entry(
        tmp_path,
        dedent("""\
            real(knd), intent(out) :: a(:)
            real(knd), intent(in) :: b(:)
            integer, intent(in) :: n"""),
        "call helper(a,b,n)",
        arguments="a,b,n",
        helpers=dedent("""\
            ! kernel
            subroutine helper(dst,src,n)
            real(knd), intent(out) :: dst(:)
            real(knd) :: src(:)
            integer :: n,i
            do i=1,n
             dst(i)=src(i)+1.0_knd
            enddo
            end subroutine
            """),
    )
    loop = narrow(function.body.statements[0], Loop)
    value = narrow(narrow(loop.body.statements[0], Assignment).value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is function.parameters[1]
    assert value.left.symbol.intent == "in"


def test_assignment_to_function_reference_is_rejected(
    tmp_path: Path,
) -> None:
    statement = "f(a(1)) = 1.0_knd"
    path = write_example(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a)
                real(knd), intent(inout) :: a(:)
                {statement}
            end subroutine entry
            pure real(knd) function f(y)
                real(knd), value :: y
                f = y
            end function f
            """),
    )
    with pytest.raises(
        CompilationError, match="unknown or undeclared variable f"
    ) as failure:
        lower_file(path, "entry")

    lines = [line.strip() for line in path.read_text().splitlines()]
    assert failure.value.location is not None
    assert failure.value.location.file_line.line == lines.index(statement) + 1


def lower_reference_loop(tmp_path: Path, reference: str) -> Loop:
    """
    Lower an entry that assigns `reference`, a reference to a **Helper**, to
    each element of `a`, and return its loop.

    The Helpers are `twice(y)`, which returns `2 * y`, and `subtract(x, y)`,
    which returns `x - y`.
    """
    path = write_example(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a, n)
                real(knd), intent(inout) :: a(:)
                integer, intent(in) :: n
                integer :: i
                do i = 1, n
                    a(i) = {reference}
                end do
            end subroutine entry
            pure real(knd) function twice(y)
                real(knd), intent(in) :: y
                twice = 2 * y
            end function twice
            pure real(knd) function subtract(x, y)
                real(knd), intent(in) :: x, y
                subtract = x - y
            end function subtract
            """),
    )
    loop = lower_file(path, "entry").body.statements[0]
    assert isinstance(loop, Loop)
    return loop


@pytest.mark.parametrize(
    ("keyword", "positional"),
    [
        ("twice(y=a(i))", "twice(a(i))"),
        ("subtract(y=a(1), x=a(i))", "subtract(a(i), a(1))"),
        ("subtract(a(i), y=a(1))", "subtract(a(i), a(1))"),
        # fparser reads a reference with a REAL literal argument as a structure
        # constructor too, because no subscript can be one.
        ("subtract(a(i), 1.0_knd)", "subtract(a(i), (1.0_knd))"),
    ],
)
def test_reference_read_as_structure_constructor_lowers_as_positional(
    tmp_path: Path, keyword: str, positional: str
) -> None:
    assert lower_reference_loop(tmp_path, keyword) == lower_reference_loop(
        tmp_path, positional
    )


def test_structure_constructor_of_derived_type_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / "kernels.f90"
    path.write_text(
        dedent("""\
            module example
            implicit none
            type point
                real(8) :: x
            end type point
            contains
            subroutine entry(a)
                real(8), intent(inout) :: a(:)
                a(1) = point(x=a(1))
            end subroutine entry
            end module example
            """)
    )
    with pytest.raises(
        CompilationError,
        match=r"unsupported expression Structure_Constructor: point\(x = a\(1\)\)",
    ):
        lower_file(path, "entry")


@pytest.mark.parametrize(
    ("action", "message"),
    [("a(1)=missing", "unknown or undeclared"), ("n=0", "cannot write INTENT")],
)
def test_single_line_action_errors_retain_enclosing_source_line(
    tmp_path: Path, action: str, message: str
) -> None:
    statement = f"if(n>0) {action}"
    path = write_example(
        tmp_path,
        write_entry(
            declare_array_and_size("inout"),
            statement,
        ),
    )
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.path == str(path)
    assert (
        failure.value.location.file_line.line
        == path.read_text().splitlines().index(statement) + 1
    )
    assert failure.value.location.inlined_through_chain == ()


@pytest.mark.parametrize(
    "invalid", [False, True], ids=["lowered-action", "action-error"]
)
def test_inlined_single_line_actions_preserve_source_and_call_lines(
    tmp_path: Path, invalid: bool
) -> None:
    statement = "if(n>0) a(1)=" + ("missing" if invalid else "1")
    call = "if(n>0) call helper(a,n)"
    path = write_example(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine helper(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            {statement}
            end subroutine helper
            """)
        + write_entry(declare_array_and_size("inout"), call),
    )
    if invalid:
        with pytest.raises(
            CompilationError, match="unknown or undeclared"
        ) as failure:
            lower_file(path, "entry")
        location = failure.value.location
    else:
        function = lower_file(path, "entry")
        entry_if = narrow(function.body.statements[0], If)
        helper_if = narrow(entry_if.then_body.statements[0], If)
        location = helper_if.then_body.statements[0].location
    assert location is not None
    source = path.read_text().splitlines()
    assert location.file_line.path == str(path)
    assert location.file_line.line == source.index(statement) + 1
    assert location.inlined_through_chain == (
        InlinedThroughCall(
            "entry", FileLine(str(path), source.index(call) + 1), "helper"
        ),
    )


@pytest.mark.parametrize(
    "call", ["call sub(i, t)", "t = fun(i)"], ids=["subroutine", "function"]
)
def test_helper_called_in_loop_sees_its_counter(
    tmp_path: Path, call: str
) -> None:
    # The `k` loop indexes the private array `w`, so it is written out once per
    # iteration.
    # Its bounds are `i - 1` and `i + 1`, which is allowed only if `i` is the
    # counter of a loop around the call.
    path = write_example(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a, n)
                integer, intent(in) :: n
                real(knd), intent(inout) :: a(:)
                real(knd) :: t
                integer :: i
                do i = 1, n
                    {call}
                    a(i) = t
                end do
            end subroutine entry
            pure subroutine sub(p, r)
                integer, intent(in) :: p
                real(knd), intent(out) :: r
                real(knd) :: w(3)
                integer :: k
                w = 1.0_knd
                r = 0.0_knd
                do k = p - 1, p + 1
                    r = r + w(k - p + 2)
                end do
            end subroutine sub
            pure function fun(p) result(r)
                integer, intent(in) :: p
                real(knd) :: r
                real(knd) :: w(3)
                integer :: k
                w = 1.0_knd
                r = 0.0_knd
                do k = p - 1, p + 1
                    r = r + w(k - p + 2)
                end do
            end function fun
            """),
    )
    (loop,) = lower_file(path, "entry").body.statements
    assert isinstance(loop, Loop)
    assert not any(isinstance(item, Loop) for item in loop.body.statements)


def _write_scales(name: str, specification: str, interface: str) -> str:
    """Write two modules with a `scale`, the second of which calls `name`."""
    return dedent(f"""\
        module other
        implicit none
        contains
        pure subroutine scale(x)
          real(8), intent(inout) :: x
          x = 2 * x
        end subroutine
        end module
        module flow
        {specification}
        implicit none
        {interface}
        contains
        pure subroutine scale(x)
          real(8), intent(inout) :: x
          x = 3 * x
        end subroutine
        pure subroutine double(x)
          real(8), intent(inout) :: x
          x = 2 * x
        end subroutine
        subroutine entry(a)
          real(8), intent(inout) :: a(:)
          integer :: i
          do i = 1, size(a)
            call {name}(a(i))
          end do
        end subroutine
        end module
        """)


@pytest.mark.parametrize(
    ("name", "specification", "interface"),
    [
        # A generic name may mean another routine than its namesake.
        pytest.param(
            "scale",
            "",
            "interface scale\nmodule procedure scale, double\nend interface",
            id="generic",
        ),
        # A name that only another module of the file has.
        pytest.param("grow", "use other, only: grow => scale", "", id="used"),
        pytest.param("missing", "", "", id="missing"),
    ],
)
def test_call_of_other_than_modules_own_routine_is_refused(
    tmp_path, name, specification, interface
):
    source = _write_scales(name, specification, interface)
    with pytest.raises(CompilationError, match="unknown or external kernel"):
        lower_source(tmp_path, source, "flow::entry")
