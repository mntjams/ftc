"""Lower compiler-owned source text with deterministic diagnostic identity."""

from __future__ import annotations

from fparser.common.readfortran import FortranStringReader
from fparser.two.utils import FortranSyntaxError

from compiler.frontend.lowering import _lower_tree
from compiler.frontend.syntax import parser
from compiler.ir import CompilationError, FunctionIR, SourceLocation


def lower_source(source: str, entry: str, *, source_name: str) -> FunctionIR:
    """Use the ordinary frontend without publishing a temporary source file."""
    if not source_name:
        raise CompilationError(
            "compiler-owned source requires text and a stable source identity"
        )
    try:
        tree = parser()(FortranStringReader(source, ignore_comments=False))
    except FortranSyntaxError as error:
        raise CompilationError(
            "invalid compiler-owned Fortran syntax: " + str(error),
            SourceLocation(source_name),
        ) from error
    return _lower_tree(tree, source_name, entry)
