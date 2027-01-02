"""Model integer bounds and subscript tuples before extracting Entries."""

from collections.abc import Sequence
from typing import NamedTuple

import islpy as isl
from fparser.two.utils import Base

from compiler.analysis.affine import Affine, Remainder
from compiler.analysis.iteration_space import (
    Bounds,
    compute_maximum_trips,
    has_initial_reads,
    make_iteration_set,
)
from compiler.frontend.arguments import pair_arguments
from compiler.frontend.resolver import Declared
from compiler.frontend.syntax import (
    get_operator,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_operands,
    unwrap_parentheses,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.names import Unchanged, list_subscripts
from compiler.source_analysis.routines import Loop, normalize
from compiler.source_analysis.value_types import means_intrinsic


def read_value(node: Base, scopes: Scopes) -> Affine:
    """Accept only scalar integer arithmetic with a known ISL meaning."""
    node = unwrap_parentheses(node)
    kind = kind_of(node)
    if kind == "Int_Literal_Constant":
        return Affine(int(str(node).split("_")[0]))
    if kind == "Name":
        name = normalize(node)
        origin = scopes.find_declaration(name, node)
        if not isinstance(origin, Declared):
            raise Unchanged("unknown declaration")
        declaration = scopes.names.modules.read_declaring(
            origin
        ).declarations.get(origin.name)
        if (
            declaration
            and declaration.dtype.lower() == "integer"
            and declaration.bounds is None
        ):
            return Affine.make_variable("v_" + name)
    if kind in {"Level_2_Expr", "Level_2_Unary_Expr", "Add_Operand"}:
        operator = get_operator(node)
        operands = [read_value(item, scopes) for item in list_operands(node)]
        if operator in {"+", "-"}:
            last = operands[-1].scale(-1 if operator == "-" else 1)
            return last if len(operands) == 1 else operands[0].add(last)
        if operator == "*":
            for value, factor in (operands, reversed(operands)):
                if not factor.terms and not factor.remainders:
                    return value.scale(factor.constant)
    if (
        kind == "Intrinsic_Function_Reference"
        and get_reference_name(node) == "mod"
        and means_intrinsic("mod", node, scopes)
    ):
        args = pair_arguments(
            ("a", "p"), list_actual_arguments(node)
        ).find_matched()
        if (
            args
            and len(args) == 2
            and kind_of(unwrap_parentheses(args["p"])) == "Int_Literal_Constant"
        ):
            divisor = read_value(args["p"], scopes).constant
            if divisor > 1:
                term = Remainder(read_value(args["a"], scopes), divisor)
                return Affine(remainders=((term, 1),))
    raise Unchanged("unknown integer expression")


def read_bounds(chain: Sequence[Loop], scopes: Scopes) -> list[Bounds]:
    """Read bounds in source order. Each iterator is local to its loop."""
    loops = []
    for loop in chain:
        counter = loop.counter
        if counter is None:
            raise Unchanged("not a counted loop")
        step = (
            read_value(counter.step, scopes)
            if counter.step is not None
            else Affine(1)
        )
        if step.terms or step.remainders or not step.constant:
            raise Unchanged("unknown or zero step")
        loops.append(
            Bounds(
                "v_" + counter.name,
                read_value(counter.lower, scopes),
                read_value(counter.upper, scopes),
                step.constant,
            )
        )
    if has_initial_reads(loops):
        raise Unchanged("initial value of an iterator")
    return loops


_OPERATORS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "pdiv_q": "/",
    "and_": ".and.",
    "and_then": ".and.",
    "or_": ".or.",
    "or_else": ".or.",
    "ge": ">=",
    "gt": ">",
    "le": "<=",
    "lt": "<",
    "eq": "==",
}


def _write_integer(expr: isl.AstExpr) -> str:
    """Write ISL's piecewise maximum in wide Fortran arithmetic."""
    if expr.get_type() == isl.ast_expr_type.int:
        return f"{expr.get_val().to_python()}_8"
    if expr.get_type() == isl.ast_expr_type.id:
        return f"int({expr.get_id().get_name()[2:]},8)"
    op = isl.ast_expr_op_type(expr.get_op_type()).name
    args = [
        _write_integer(expr.get_op_arg(i)) for i in range(expr.get_op_n_arg())
    ]
    if op in {"cond", "select"}:
        test, yes, no = args
        return f"merge({yes},{no},{test})"
    if op == "minus":
        return f"(-{args[0]})"
    if op in {"min", "max"}:
        return f"{op}({','.join(args)})"
    left, right = args
    if op in {"pdiv_r", "zdiv_r"}:
        return f"mod({left},{right})"
    if op == "fdiv_q":
        return f"(({left}-modulo({left},{right}))/{right})"
    if op not in _OPERATORS:
        raise Unchanged("unknown ISL operation")
    return f"({left} {_OPERATORS[op]} {right})"


class Row(NamedTuple):
    extent: str
    step: int


def describe_row(chain: Sequence[Loop], scopes: Scopes) -> Row:
    """Count the longest row for the slots of a scalar reduction."""
    loops = read_bounds(chain, scopes)
    return Row(_write_integer(compute_maximum_trips(loops)), loops[-1].step)


def are_disjoint(
    chain: Sequence[Loop], scopes: Scopes, written: Base, reads: Sequence[Base]
) -> bool:
    """Compare every read with all writes, even across different iterations."""
    try:
        loops = read_bounds(chain, scopes)

        rank = len(list_subscripts(written))

        def find_elements(node: Base) -> isl.Set:
            if len(list_subscripts(node)) != rank:
                raise Unchanged("different ranks")
            return make_iteration_set(
                loops,
                [read_value(value, scopes) for value in list_subscripts(node)],
            )

        changed = find_elements(written)
        return all(changed.is_disjoint(find_elements(node)) for node in reads)
    except (Unchanged, isl.Error):
        return False
