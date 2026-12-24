"""
The compiler's view of fparser trees: one parser, node kinds and parts, declared
types.

Every pass reads Fortran text through ``parse_fortran``, which keeps the trees
of the texts it parsed last. The passes of a preparation each walk all the
sources of an application and most leave most sources as they are, so a pass
finds most of its trees already parsed. A tree is shared with other callers
and must not be changed.
"""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cache
from typing import IO, TYPE_CHECKING, Any, NamedTuple, cast

from fparser.common.readfortran import (
    Comment,
    CppDirective,
    FortranFileReader,
    FortranReaderBase,
    FortranStringReader,
    Line,
)
from fparser.two.Fortran2003 import (
    Execution_Part,
    Function_Subprogram,
    Internal_Subprogram_Part,
    Module_Stmt,
    Name,
    Program,
    Specification_Part,
    Subroutine_Subprogram,
)
from fparser.two.Fortran2008.intrinsics_f08 import Intrinsic_Name
from fparser.two.parser import ParserFactory
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import Base, BlockBase, EndStmtBase, walk

from compiler.ir.kinds import CHARACTER_KIND, DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.kinds import KindScope
    from compiler.ir import SourceLocation

# More trees than an application has sources, so that a pass over all of them
# does not evict the trees the next pass reads.
# A tree takes some tens of times the memory of its text.
_KEPT_TREES = 256

# The types of double precision, by the names they are declared with.
_DOUBLE = {"double precision": "real", "double complex": "complex"}

# The names of the intrinsic functions, in lower case.
INTRINSIC_FUNCTIONS = frozenset(
    name.lower() for name in cast("list[str]", Intrinsic_Name.function_names)
)

# The statements that open a routine.
_ROUTINE_HEADERS = frozenset({"Function_Stmt", "Subroutine_Stmt"})

# The name of a module that fparser does not know.
# The ':' keeps it apart from every Fortran name.
_ELSEWHERE = "fort:elsewhere"

# The name of the scope that a piece parsed alone stands in.
_PIECE = "fort:piece"

# A node, or a tuple or list of nodes as fparser holds some parts of a node.
NodeOrSequence = Base | Sequence[Any]


# fparser 0.2.5 lacks the separate module subprogram of Fortran 2008.
# Use its grammar for a named scope, its statements and its internal routines.
class Module_Routine_Stmt(Module_Stmt):
    """Open a separate module routine by name."""

    @staticmethod
    def match(string: str):
        if match := _SEPARATE_HEADER.fullmatch(string):
            return "MODULE PROCEDURE", Name(match[1])
        return None


class End_Routine_Stmt(EndStmtBase):
    """Close a separate module routine, optionally by name."""

    @staticmethod
    def match(string: str):
        return EndStmtBase.match("PROCEDURE", Name, string)


class Separate_Module_Subprogram(BlockBase):
    """A module routine whose **Header** is given by its interface."""

    @staticmethod
    def match(reader: FortranReaderBase):
        return BlockBase.match(
            Module_Routine_Stmt,
            [Specification_Part, Execution_Part, Internal_Subprogram_Part],
            End_Routine_Stmt,
            reader,
        )


@cache
def load_parser() -> type[Program]:
    """
    Load the Fortran 2008 parser.

    It is created once: creating one registers all its syntax classes.
    """
    # Creating a parser clears fparser's symbol tables.
    with _set_symbol_tables_aside():
        parser = ParserFactory().create(std="f2008")

        # Only after CONTAINS, where a routine list cannot appear.
        Base.subclasses["Module_Subprogram"].append(Separate_Module_Subprogram)
        Base.subclasses[End_Routine_Stmt.__name__] = []
        return parser


# The trees of the texts parsed last, by their text; the one used last comes
# last.
_TREES: OrderedDict[str, Program] = OrderedDict()


def parse_fortran(text: str) -> Program:
    """
    Parse the free-form Fortran text of a source into a tree, comments kept.

    The tree is shared, so it must not be changed.
    """
    tree = _TREES.get(text)
    if tree is None:
        tree = _TREES[text] = _parse_source(text)
        if len(_TREES) > _KEPT_TREES:
            _TREES.popitem(last=False)
    else:
        _TREES.move_to_end(text)
    return tree


def take_fortran_tree(text: str) -> Program:
    """
    Parse the free-form Fortran text of a source into a tree for the caller
    alone, comments kept: the caller may change it.

    A tree that the text's last parse left among the shared ones is taken
    from them, which saves parsing the text again.
    """
    tree = _TREES.pop(text, None)
    return tree if tree is not None else _parse_source(text)


def _parse_source(text: str, cut_from_module: bool = False) -> Program:
    """
    Parse free-form Fortran text, comments kept.

    ``cut_from_module`` is ``run_parser``'s.
    """
    return run_parser(lambda: open_text_reader(text), cut_from_module)


class _KeepingIncludeLines(FortranReaderBase):
    """
    A reader that keeps INCLUDE lines.

    It gives each INCLUDE line as a line, which the parser reads as an INCLUDE
    statement, and never reads the file that the line names.
    fparser's own readers read that file in where they find it: in the
    process's working directory or next to the source, whatever form they
    guess for it. What a tree shows would then depend on files that no source
    holds, and the INCLUDE line that tells an analysis so would be gone.
    """

    def next(self, ignore_comments: bool | None = None) -> Line | Comment:
        # ``FortranReaderBase.next`` reads in the file of an INCLUDE line that
        # ``_next`` gives.
        # Like it, end the text at an error of the reading.
        if ignore_comments is None:
            ignore_comments = self._ignore_comments
        try:
            return self._next(ignore_comments)
        except StopIteration:
            raise
        except Exception as error:
            raise StopIteration from error


class _TextReader(_KeepingIncludeLines, FortranStringReader):
    """A reader of a text that keeps its INCLUDE lines."""


class _FileReader(_KeepingIncludeLines, FortranFileReader):
    """A reader of a file that keeps its INCLUDE lines."""


def open_text_reader(text: str) -> FortranReaderBase:
    """
    Open a reader of the free-form Fortran ``text``, comments kept.

    The reader reads no file that an INCLUDE line names.
    """
    return _TextReader(text, ignore_comments=False)


def open_file_reader(file: str | IO[str]) -> FortranReaderBase:
    """
    Open a reader of a Fortran file, comments kept.

    ``file`` is a path or an open file named as one, whose name and text tell
    its form.
    The reader reads no file that an INCLUDE line names.
    """
    return _FileReader(file, ignore_comments=False)


def parse_fortran_once(text: str) -> Program:
    """
    Parse free-form Fortran text that is read once, comments kept.

    The tree takes no place among the kept trees. For a piece of a source or a
    made-up unit around an expression, whose tree nothing asks for again. A
    routine at the top level of the text may be cut from its module.
    """
    return _parse_source(text, cut_from_module=True)


def run_parser(
    open_reader: Callable[[], FortranReaderBase], cut_from_module: bool = False
) -> Program:
    """
    Parse the text that ``open_reader``'s readers read with the process's one
    parser, as a fresh process would.

    ``open_reader`` opens a new reader of the text at each call: the text is
    read once for the routines that it declares, and once by the parser. A
    reference to such a routine reads as one, also where an intrinsic
    function has its name: ``scale(x)`` in a module whose routine ``scale``
    takes one argument, where the intrinsic SCALE takes two.

    ``cut_from_module`` says that a routine at the top level of the text may
    be cut from its module, whose routines the text leaves out: a reference in
    it that the intrinsic function of its name cannot take reads as one to
    such a routine.

    The parse leaves fparser's symbol tables as it found them, also where it
    fails. Raises ``FortranSyntaxError`` where the text is no valid Fortran.
    """
    parser = load_parser()
    declarations = _read_declarations(open_reader())
    with (
        _set_symbol_tables_aside(),
        _declare_in_scopes(declarations, cut_from_module),
    ):
        return parser(open_reader())


# The names of a scope and of the scopes it stands in, from the outermost, as
# fparser names them: ``("flow", "step")`` for a routine ``step`` of a module
# ``flow``.
_ScopeNames = tuple[str, ...]


@dataclass
class _Declarations:
    """The routines and generic interfaces that one scope declares."""

    # The lower-case names of the routines that it defines, or that an
    # interface body, an EXTERNAL statement or a PROCEDURE declaration
    # declares.
    routines: set[str] = field(default_factory=set[str])

    # The names of its generic interfaces: ``scale`` for ``interface scale``.
    generics: set[str] = field(default_factory=set[str])


class _Block(Enum):
    """
    A block of statements, other than a routine, that ``_read_declarations``
    follows.
    """

    # An interface block, whose bodies declare routines of the scope around.
    INTERFACE = auto()

    # A block whose declarations bind no routine to the scope around, or
    # whose scope fparser names by a count: a derived-type definition, a
    # BLOCK construct and BLOCK DATA.
    HIDING = auto()


# The name that fparser gives the scope of a main program without a PROGRAM
# statement.
_MAIN_PROGRAM = "fparser2:main_program"

# A FUNCTION or SUBROUTINE statement, after the words and type spec before
# the keyword: ``pure real(kind(1d0)) function scale(x)`` gives ``scale``.
_HEADER = re.compile(
    r"(?:\w+\s*(?:\*\s*(?:\d+|\(.*\))|\(.*\))?\s+)*"
    r"(?:function|subroutine)\s+(\w+)"
)

# A statement that ends a unit, a routine or a block: ``end``,
# ``end module flow``, ``endfunction``, ``end interface operator(+)``.
_END = re.compile(
    r"end\s*(?:(?:module|submodule|program|function|subroutine|procedure"
    r"|block\s*data|block|type)(?:\s+\w+)?"
    r"|interface(?:\s+\w+|\s*(?:operator|assignment|read|write)\s*\(.*\))?)?"
)

# The statements that open a unit with a scope, and give its name.
_UNITS = [
    re.compile(r"module\s+(\w+)"),
    re.compile(r"submodule\s*\(.*\)\s*(\w+)"),
    re.compile(r"program\s+(\w+)"),
]

# An INTERFACE statement, which gives the name of a generic interface:
# ``scale`` of ``interface scale``, none of ``interface operator(+)``.
_INTERFACE = re.compile(
    r"(?:abstract\s+)?interface"
    r"(?:\s+(\w+)|\s*(?:operator|assignment|read|write)\s*\(.*\))?"
)

# The statements that open a hiding block: a derived-type definition, a
# BLOCK construct and BLOCK DATA.
# ``type(point) :: p`` declares a variable, and ``type is (real)`` opens a
# branch of a SELECT TYPE construct.
_HIDING = re.compile(
    r"type(?:\s*,[^:]*::|\s*::|\s+(?!is\b))\s*\w+(?:\s*\(.*\))?"
    r"|block|block\s*data(?:\s+\w+)?"
)

# A separate body opens a named scope, like an explicit **Header**.
# The same statement in a generic interface only lists a routine.
_SEPARATE_HEADER = re.compile(r"module\s+procedure\s+(\w+)", re.I)

# An EXTERNAL statement or a PROCEDURE declaration, which gives the names it
# declares: ``p => null(), q`` of ``procedure(shape), pointer :: p => null(),
# q``.
_ROUTINE_DECLARATIONS = [
    re.compile(r"external\b\s*(?:::)?\s*(\w.*)"),
    re.compile(
        r"procedure\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
        r"\s*(?:,[^:]*)?(?:::)?\s*(\w.*)"
    ),
]


def _read_declarations(
    reader: FortranReaderBase,
) -> dict[_ScopeNames, _Declarations]:
    """
    Read the routines and generic interfaces that each scope of a text
    declares.

    For a module ``flow`` whose routines are ``step`` and ``scale``, where
    ``step`` has a routine ``inner`` of its own: ``step`` and ``scale`` for
    ``("flow",)``, and ``inner`` for ``("flow", "step")``.

    Empty where the statements that open and end units, routines and blocks
    do not pair up.
    """
    # The units, routines and blocks open at a statement, from the outermost:
    # for each one with a scope, the name of the scope.
    open_blocks: list[str | _Block] = []

    declarations: defaultdict[_ScopeNames, _Declarations] = defaultdict(
        _Declarations
    )
    for item in reader:
        if not isinstance(item, Line) or isinstance(item, CppDirective):
            continue

        statement = item.line.lower()
        if _END.fullmatch(statement):
            if not open_blocks:
                return {}
            open_blocks.pop()
            continue

        header = _HEADER.match(statement)
        opened = header[1] if header else _read_opened(statement, open_blocks)

        # A main program may begin without a PROGRAM statement.
        if not open_blocks and opened is None:
            open_blocks.append(_MAIN_PROGRAM)

        if _Block.HIDING not in open_blocks:
            scope_names = tuple(
                name for name in open_blocks if isinstance(name, str)
            )
            if header:
                declarations[scope_names].routines.add(header[1])
            else:
                _add_declarations(statement, declarations[scope_names])

        if opened is not None:
            open_blocks.append(opened)

    return {} if open_blocks else dict(declarations)


def _read_opened(
    statement: str, open_blocks: Sequence[str | _Block]
) -> str | _Block | None:
    """
    Read what a statement other than a routine's header opens: the name of a
    unit's scope, a block, or None for nothing.
    """
    for unit in _UNITS:
        if opened := unit.fullmatch(statement):
            return opened[1]

    if _INTERFACE.fullmatch(statement):
        return _Block.INTERFACE

    in_interface = bool(open_blocks) and open_blocks[-1] is _Block.INTERFACE
    if not in_interface and (body := _SEPARATE_HEADER.fullmatch(statement)):
        return body[1]

    if _HIDING.fullmatch(statement):
        return _Block.HIDING
    return None


def _add_declarations(statement: str, declarations: _Declarations) -> None:
    """
    Add what a statement other than a routine's header declares to the
    declarations of its scope: the routines of an EXTERNAL statement or a
    PROCEDURE declaration, or the name of a generic interface.
    """
    if (interface := _INTERFACE.fullmatch(statement)) and interface[1]:
        declarations.generics.add(interface[1])

    for declaration in _ROUTINE_DECLARATIONS:
        if declared := declaration.fullmatch(statement):
            declarations.routines.update(
                name.split("=>")[0].strip() for name in declared[1].split(",")
            )


@contextmanager
def _declare_in_scopes(
    declarations: Mapping[_ScopeNames, _Declarations], cut_from_module: bool
) -> Generator[None]:
    """
    Declare in each scope that fparser enters while the block runs what
    ``declarations`` gives for it.

    fparser reads a reference as one to an intrinsic function where no scope
    it stands in declares the name. Of its own, it declares the names of
    variables and of what USE statements bring, but no routines.
    ``cut_from_module`` is ``run_parser``'s.
    """
    enter_scope = SYMBOL_TABLES.enter_scope

    def enter_declaring(name: str, node: Base | None = None) -> None:
        enter_scope(name, node)
        scope = SYMBOL_TABLES.current_scope
        assert scope is not None
        declared = declarations.get(_read_scope_names(scope), _Declarations())
        for routine in declared.routines:
            scope.add_data_symbol(routine, "routine")

        # A generic interface with the name of an intrinsic function extends
        # the intrinsic.
        extends = bool(declared.generics & INTRINSIC_FUNCTIONS)
        top_routine = scope.parent is None and kind_of(node) in _ROUTINE_HEADERS

        # A separate body inherits names from an interface that the parser
        # may not have seen, such as an array dummy named SCALE.
        inherits = isinstance(node, Module_Routine_Stmt)
        if extends or inherits or (cut_from_module and top_routine):
            _use_unknown_module(scope)

    SYMBOL_TABLES.enter_scope = enter_declaring
    try:
        yield
    finally:
        del SYMBOL_TABLES.enter_scope


def _read_scope_names(scope: SymbolTable) -> _ScopeNames:
    """Read the names of a scope and of the scopes it stands in."""
    names: list[str] = []
    table: SymbolTable | None = scope
    while table is not None:
        names.append(table.name)
        table = table.parent
    return tuple(reversed(names))


def _use_unknown_module(scope: SymbolTable) -> None:
    """
    Let a scope use all of the module ``_ELSEWHERE``, which fparser does not
    know.

    fparser then reads a reference in the scope that the intrinsic function
    of its name cannot take as one to a routine of the module, as it does in
    a submodule, whose host it cannot see.
    """
    scope.add_use_symbols(_ELSEWHERE)


def parse_alone[Node: Base](
    syntax: type[Node], source: str | FortranReaderBase
) -> Node:
    """
    Parse a piece of Fortran with no unit around it as the node ``syntax``,
    such as an ``Expr`` or a ``Part_Ref``, as a fresh process would.

    ``parse_alone(Expr, "min(n, 2)")`` reads the intrinsic. The piece may name
    routines of the source it is cut from: ``parse_alone(Expr, "scale(x)")``
    reads a reference to a routine, as the intrinsic SCALE takes two
    arguments. Raises ``NoMatchError`` where the text is no such node.
    """
    # The syntax classes exist once a parser has been created.
    load_parser()
    with _set_symbol_tables_aside():
        _use_unknown_module(SYMBOL_TABLES.add(_PIECE))
        SYMBOL_TABLES.enter_scope(_PIECE)

        return syntax(source)


@contextmanager
def _set_symbol_tables_aside() -> Generator[None]:
    """
    Give fparser empty symbol tables while the block runs, and put back the
    ones it had afterwards, also where the block raises.

    fparser keeps its symbol tables in a global of the process. They hold the
    nodes of the trees parsed, and fparser reads their declarations to tell an
    array from a function: a parse of a unit adds to the symbol table of a
    unit of the same name parsed before, where ``abs(x)`` reads as an element
    of an array ``abs`` that the earlier text declared. A parse that fails can
    leave its scope current, and a later parse then nests in it.

    The symbol tables put back may belong to another user of fparser in the
    process, in the middle of a parse of its own. fparser has no method that
    puts back symbol tables or a current scope, so this sets its attributes.
    """
    tables, scope = SYMBOL_TABLES._symbol_tables, SYMBOL_TABLES.current_scope
    SYMBOL_TABLES.clear()
    try:
        yield
    finally:
        SYMBOL_TABLES._symbol_tables = tables
        SYMBOL_TABLES._current_scope = scope


# The syntax classes of a submodule's specification part, which only add
# constraint C1112 to those of other scopes, by the names of those.
_CONSTRAINED_KINDS = {
    "Specification_Part_C1112": "Specification_Part",
    "Implicit_Part_C1112": "Implicit_Part",
}


def kind_of(node: object) -> str:
    """
    Return the name of a node's syntax class, such as ``Assignment_Stmt``.

    A submodule's specification part is a ``Specification_Part``, as any
    other scope's.
    """
    kind = type(node).__name__
    return _CONSTRAINED_KINDS.get(kind, kind)


def list_children(node: NodeOrSequence | None) -> Sequence[Any]:
    """
    List a construct's statements, a statement's items, or the members of a
    tuple or list.

    Empty for anything else.
    """
    if isinstance(node, (tuple, list)):
        return node
    return getattr(node, "content", getattr(node, "items", ())) or ()


def walk_nodes(node: NodeOrSequence) -> Iterator[Base]:
    """
    Yield syntax nodes in tree order, including nodes in nested lists.

    fparser's walk skips lists such as the bounds and step of an array
    constructor's implied DO.
    """
    if isinstance(node, Base):
        yield node
    for child in list_children(node):
        if isinstance(child, (Base, tuple, list)):
            yield from walk_nodes(child)


def find_part(node: NodeOrSequence | None, name: str) -> Base | None:
    """Find the first child of the given kind, or None."""
    return next(
        (child for child in list_children(node) if kind_of(child) == name), None
    )


def require_part(node: Base, name: str) -> Base:
    """
    Find the first child of the given kind, for a part the grammar requires.

    Such a part is the DO statement of a DO construct; a node without it
    raises ``ValueError``. A part that may be missing (a
    ``Specification_Part``, an ``Execution_Part``) is ``find_part``'s.
    """
    part = find_part(node, name)
    if part is None:
        raise ValueError(f"A {kind_of(node)} without its {name}")
    return part


def get_assignment_target(statement: Base) -> Base:
    """Read what an assignment statement assigns: ``a(i)`` in ``a(i) = b``."""
    return statement.items[0]


def list_constructor_values(node: Base) -> Sequence[Base]:
    """Read the values of an array constructor, such as x and y in [x, y]."""
    listed = node.items[1]
    return (
        list_children(listed)
        if kind_of(listed) == "Ac_Value_List"
        else (listed,)
    )


def get_assignment_value(statement: Base) -> Base:
    """
    Read the expression an assignment statement assigns: ``b`` in ``a = b``.
    """
    return statement.items[2]


def get_pointer_target(statement: Base) -> Base:
    """
    Read the target of a pointer assignment statement: ``b`` in ``p => b``.
    """
    return statement.items[2]


def get_allocation_object(allocation: Base) -> Base:
    """
    Read the object of an Allocation node: ``work`` in ``allocate(work(2))``.
    """
    return allocation.items[0]


class DoCounter(NamedTuple):
    """The variable and limits of a counted DO."""

    variable: Base
    lower: Base
    upper: Base
    step: Base | None = None

    @property
    def name(self) -> str:
        """The lower-case name of the loop variable."""
        return str(self.variable).lower()

    @property
    def limits(self) -> tuple[Base, ...]:
        """The bounds and any explicit step, in source order."""
        if self.step is None:
            return self.lower, self.upper
        return self.lower, self.upper, self.step


def find_do_counter(node: Base) -> DoCounter | None:
    """Find the counter of a DO construct, DO statement or loop control."""
    if kind_of(node) == "Block_Nonlabel_Do_Construct":
        statement = find_part(node, "Nonlabel_Do_Stmt")
        if statement is None:
            return None
        node = statement

    control = node if kind_of(node) == "Loop_Control" else node.items[1]
    if control is None or len(control.items) < 2 or not control.items[1]:
        return None

    variable, limits = control.items[1]
    return DoCounter(variable, *limits)


def get_counted_variable(control: Base) -> Base:
    """
    Read the loop variable of an implied-DO control or FORALL triplet:
    ``i`` in ``i = 1, n`` or ``i = 1:n``.
    """
    return control.items[0]


def unwrap_substring(node: Base) -> Base:
    """
    Read the variable reference under a substring or array section with a
    substring range: ``s`` for ``s(1:2)``, ``a(i)`` for ``a(i)(1:2)``.
    """
    while kind_of(node) in {"Substring", "Array_Section"}:
        node = node.items[0]
    return node


def unwrap_parentheses(node: Base) -> Base:
    """
    Read the expression inside any surrounding parentheses: ``x`` for ``((x))``.
    """
    while kind_of(node) == "Parenthesis":
        node = node.items[1]
    return node


def get_left_operand(expression: Base) -> Base:
    """
    Read the left operand of a binary expression: ``a`` in ``a == b``.
    """
    return expression.items[0]


def get_operator(operation: Base) -> str:
    """
    Read the operator of a unary or binary operation, as written: ``+`` for
    ``a + b``, ``-`` for ``-a``, ``.TWICE.`` for ``.twice. x``.
    """
    items = operation.items
    return str(items[0] if len(items) == 2 else items[1])


def list_operands(operation: Base) -> list[Base]:
    """
    List the operands of a unary or binary operation: ``a`` and ``b`` for
    ``a + b``, ``x`` for ``-x``.
    """
    items = operation.items
    return [items[1]] if len(items) == 2 else [items[0], items[2]]


def get_initial_target(declaration: Base) -> Base:
    """
    Read what a ``Proc_Decl`` makes its procedure pointer point to at first:
    ``f`` for ``pp => f``.
    """
    return declaration.items[2]


def get_bound_name(designator: Base) -> str:
    """
    Read the lower-case binding name of the designator of a type-bound call:
    ``f`` for ``obj%f`` of ``call obj%f(x)``.
    """
    return str(designator.items[2]).lower()


def get_call_receiver(designator: Base) -> Base | None:
    """
    Read the passed-object receiver of a type-bound or procedure-pointer call
    designator: ``obj`` for ``obj%mutate``, ``objs(1)`` for ``objs(1)%mutate``.

    Returns None when ``designator`` names no receiver.
    """
    kind = kind_of(designator)
    if kind == "Procedure_Designator":
        return designator.items[0]
    if kind == "Data_Ref":
        return list_reference_parts(designator)[0]
    return None


def get_reference_name(reference: Base) -> str:
    """
    Read the lower-case name that a reference with arguments begins with.

    ``f`` for ``f(x)`` and for ``call f(x)``; ``a`` for ``a(i)``.
    """
    return str(reference.items[0]).lower()


def read_base_name(designator: Base) -> str:
    """
    Read the lower-case name of the variable that a designator starts from:
    ``points`` for ``points(j)%x(2)``.
    """
    base = unwrap_substring(designator)
    while kind_of(base) in {"Data_Ref", "Data_Pointer_Object"}:
        base = list_reference_parts(base)[0]
    return (
        str(base).lower()
        if kind_of(base) == "Name"
        else get_reference_name(base)
    )


def get_designator(reference: Base) -> Base:
    """
    Read what a reference with arguments begins with.

    ``f`` for ``f(x)`` and for ``call f(x)``; ``o%f`` for ``call o%f(x)``.
    """
    return reference.items[0]


def list_reference_parts(reference: Base) -> list[Base]:
    """
    List the parts of a component reference.

    ``a(i)``, ``b`` and ``c`` for ``a(i)%b%c``.
    """
    return list(reference.items)


def get_argument_list(reference: Base) -> Base | None:
    """
    Read the list of actual arguments of a reference with arguments.

    ``a, n=3`` for ``call scale(a, n=3)``; None for ``call step``.
    """
    return reference.items[1]


def list_actual_arguments(reference: Base) -> list[Base]:
    """
    List the actual arguments of a reference with arguments.

    ``[a, n=3]`` for ``call scale(a, n=3)``; ``[]`` for ``call step``.
    """
    return list(getattr(get_argument_list(reference), "items", ()))


class Specifier(NamedTuple):
    """
    A specifier of a statement: ``iostat=k`` of a READ statement, or ``stat=k``
    of an ALLOCATE statement.
    """

    # The keyword, in upper case: ``IOSTAT``.
    # None for one given by position, such as the unit ``buf`` of
    # ``read (buf, nml=grp)``.
    keyword: str | None

    value: Base


def get_length_variable(statement: Base) -> Base | None:
    """
    Read the variable that an INQUIRE statement gives the length of a list:
    ``n`` for ``inquire (iolength=n) a``.

    Returns None for one that asks about a unit or a file.
    """
    return statement.items[1]


def get_specifier(specifier: Base) -> Specifier:
    """
    Read a specifier of a statement: ``Specifier("NML", grp)`` for ``nml=grp``.
    """
    keyword, value = specifier.items
    return Specifier(keyword, value)


def get_namelist_group(statement: Base) -> str | None:
    """
    Read the lower-case name that a READ or WRITE statement gives a namelist
    group: ``grp`` of ``read (buf, nml=grp)`` and of ``read (buf, grp)``.

    A second specifier without a keyword names a group or, as ``fmt`` of
    ``read (buf, fmt) k``, a format; a statement with an input or output list
    has a format.
    Returns None where the statement names no group.
    """
    has_items = (
        find_part(statement, "Input_Item_List") is not None
        or find_part(statement, "Output_Item_List") is not None
    )
    for place, specifier in enumerate(
        list_children(find_part(statement, "Io_Control_Spec_List"))
    ):
        keyword, value = get_specifier(specifier)
        if keyword == "NML" or (
            keyword is None
            and place == 1
            and not has_items
            and kind_of(value) == "Name"
        ):
            return str(value).lower()
    return None


class KeywordArgument(NamedTuple):
    """An actual argument given by keyword: ``n=3``."""

    # The keyword, in lower case: ``n``.
    name: str

    value: Base


# The nodes of an actual argument given by keyword, such as `n=3`.
# fparser reads `f(n=3)` as a structure constructor where it does not know `f`:
# its name is then a `Type_Name`, and the argument a `Component_Spec`.
KEYWORD_ARGUMENTS = frozenset({"Actual_Arg_Spec", "Component_Spec"})


def get_keyword(argument: Base) -> str | None:
    """
    Read the keyword of an actual argument as it is written.

    ``N`` for ``N=3``; None for one given by position.
    """
    if kind_of(argument) not in KEYWORD_ARGUMENTS:
        return None
    return str(argument.items[0])


def get_keyword_argument(argument: Base) -> KeywordArgument | None:
    """
    Read an actual argument given by keyword.

    ``KeywordArgument("n", 3)`` for ``n=3``; None for one given by position.
    """
    keyword = get_keyword(argument)
    if keyword is None:
        return None
    return KeywordArgument(keyword.lower(), argument.items[1])


def get_actual_value(argument: Base) -> Base:
    """Read the value of an actual argument, e.g. ``x`` for ``x`` or ``a=x``."""
    if kind_of(argument) in KEYWORD_ARGUMENTS:
        return argument.items[1]
    return argument


def get_module_name(module: Base, *, lower: bool = True) -> str:
    """
    Read the name of a module: ``flow`` for ``module Flow``.

    Pass ``lower=False`` to keep the case as written.
    """
    name = str(require_part(module, "Module_Stmt").items[1])
    return name.lower() if lower else name


class SubmoduleNames(NamedTuple):
    """
    The lower-case names of a submodule and of its parent.

    ``submodule (flow:base) step`` is ``SubmoduleNames("flow", "base",
    "step")``; ``submodule (flow) base`` has no parent submodule.
    """

    # The module whose submodule it is, or whose submodule's submodule.
    ancestor: str

    # The submodule whose submodule it is; None where that is the module.
    parent: str | None

    name: str

    def write_unit_name(self) -> str:
        """Write the name of the submodule among units: ``flow:step``."""
        return f"{self.ancestor}:{self.name}"

    def write_parent_name(self) -> str:
        """
        Write the name of its parent among units: ``flow:base``, or ``flow``
        where the parent is the module.
        """
        if self.parent is None:
            return self.ancestor
        return f"{self.ancestor}:{self.parent}"


def get_submodule_names(submodule: Base) -> SubmoduleNames:
    """Read the names of a submodule and of its parent."""
    statement = require_part(submodule, "Submodule_Stmt")
    ancestor, parent = statement.items[0].items
    return SubmoduleNames(
        str(ancestor).lower(),
        None if parent is None else str(parent).lower(),
        str(statement.items[1]).lower(),
    )


def get_access_spec(statement: Base) -> str:
    """
    Read what a PUBLIC or PRIVATE statement says: ``public`` or ``private``.
    """
    return str(statement.items[0]).lower()


def list_access_names(statement: Base) -> list[str] | None:
    """
    List the lower-case names that a PUBLIC or PRIVATE statement names.

    ``["a", "b"]`` for ``private :: a, b``; None for a bare ``private``.
    """
    named = statement.items[1]
    if named is None:
        return None

    return [
        str(item).lower() for item in walk(named) if kind_of(item) == "Name"
    ]


def list_attributes(statement: Base) -> list[str]:
    """
    List the attributes that a declaration gives, as written.

    ``["PRIVATE", "POINTER"]`` for ``procedure(shape), private, pointer :: p``.
    Reads a type declaration, a PROCEDURE declaration or a derived type's
    TYPE statement.
    """
    attributes = (
        statement.items[0]
        if kind_of(statement) == "Derived_Type_Stmt"
        else statement.items[1]
    )
    return [str(item) for item in list_children(attributes)]


def declares_routine_pointers(statement: Base) -> bool:
    """
    Tell whether a PROCEDURE declaration gives the POINTER attribute.

    For example, ``procedure(f_i), pointer :: gp``.
    """
    return kind_of(statement) == "Procedure_Declaration_Stmt" and any(
        attribute.lower() == "pointer"
        for attribute in list_attributes(statement)
    )


def get_routine_interface(statement: Base) -> str | None:
    """
    Read the lower-case interface name from a PROCEDURE declaration.

    None for ``procedure() :: work`` and for a type, ``procedure(real)``.
    """
    interface = statement.items[0]
    if kind_of(interface) != "Name":
        return None

    # fparser can read a bare intrinsic type as a name.
    # PROCEDURE(integer) supplies no guarantee about the function's purity.
    name = str(interface).lower()
    if name in {
        "integer",
        "real",
        "logical",
        "complex",
        "doubleprecision",
        "doublecomplex",
        "character",
        "byte",
    }:
        return None
    return name


def list_type_parameters(statement: Base) -> list[str]:
    """
    List the lower-case type parameter names of a ``Derived_Type_Stmt``.

    ``["k", "n"]`` for ``type :: matrix(k, n)``; ``[]`` without parameters.
    """
    return [str(item).lower() for item in list_children(statement.items[2])]


def get_extended_type(statement: Base) -> str | None:
    """
    Read the lower-case name of the type that a ``Derived_Type_Stmt`` extends.

    ``base`` for ``type, extends(base) :: point``; None where it extends none.
    """
    return next(
        (
            str(item.items[1]).lower()
            for item in list_children(statement.items[0])
            if kind_of(item) == "Type_Attr_Spec"
            and str(item.items[0]).upper() == "EXTENDS"
        ),
        None,
    )


def list_declared_names(statement: Base) -> list[str]:
    """
    List the lower-case names that a declaration declares.

    ``["hook"]`` for ``procedure(shape), pointer :: hook => null()``.
    Reads a type or PROCEDURE declaration, an EXTERNAL or INTRINSIC statement,
    or a derived type's TYPE statement.
    """
    kind = kind_of(statement)
    if kind == "Derived_Type_Stmt":
        return [str(statement.items[1]).lower()]
    if kind in {"External_Stmt", "Intrinsic_Stmt"}:
        return [str(item).lower() for item in statement.items[1].items]

    # ``hook => null()`` declares ``hook``.
    return [
        str(item if kind_of(item) == "Name" else item.items[0]).lower()
        for item in statement.items[2].items
    ]


def list_names_given_values(statement: Base) -> list[str]:
    """
    List the lower-case names that a type declaration gives a value after
    ``=`` or a target after ``=>``.

    ``["p"]`` for ``integer, pointer :: p => null(), q(:)``.
    """
    return [
        str(entity.items[0]).lower()
        for entity in walk(statement)
        if kind_of(entity) == "Entity_Decl" and entity.items[3] is not None
    ]


def list_constant_names(statement: Base) -> list[str]:
    """
    List the lower-case names of the named constants that a PARAMETER
    statement defines: ``["m"]`` for ``parameter (m = n + 1)``.
    """
    _keyword, definitions = statement.items
    return [
        str(require_part(definition, "Name")).lower()
        for definition in list_children(definitions)
    ]


def find_dimension(attributes: NodeOrSequence | None) -> Base | None:
    """Find a DIMENSION attribute of a declaration or component definition."""
    return next(
        (
            item
            for item in list_children(attributes)
            if kind_of(item)
            in {"Dimension_Attr_Spec", "Dimension_Component_Attr_Spec"}
        ),
        None,
    )


def read_entity_name(entity: Base) -> str:
    """
    Read the lower-case name that an entity of a type declaration declares.
    """
    return str(entity.items[0]).lower()


def find_entity_initializer(entity: Base) -> Base | None:
    """
    Find the value that an entity of a type declaration starts with.

    For ``east`` of ``integer, parameter :: east = west + 1`` it is
    ``west + 1``. Returns None for an entity without one.
    """
    initialization = entity.items[3]
    return None if initialization is None else initialization.items[1]


def find_entity_bounds(entity: Base) -> Base | None:
    """
    Find the array bounds that an entity of a type declaration has of its own.

    For ``w`` of ``real, dimension(2) :: v, w(3)`` they are ``3``. Returns None
    for an entity without bounds of its own, such as ``v``.
    """
    return entity.items[1]


def find_entity_shape(entity: Base, dimension: Base | None) -> Base | None:
    """Read an entity's own shape, else that of its DIMENSION attribute."""
    own = find_entity_bounds(entity)
    if own is not None or dimension is None:
        return own
    return dimension.items[1]


def list_entity_names(statement: Base) -> list[str]:
    """
    List the lower-case names that the list of an attribute statement holds
    as names alone, such as SAVE, BIND, VOLATILE or INTENT.

    ``["a"]`` for ``save :: a, /work/``: the name of a COMMON block names no
    variable.
    """
    return [
        str(item).lower()
        for item in list_children(statement.items[-1])
        if kind_of(item) == "Name"
    ]


def list_equivalence_objects(statement: Base) -> list[Base]:
    """
    List the objects that an EQUIVALENCE statement makes share storage:
    ``[u, t(1), v, w]`` for ``equivalence (u, t(1)), (v, w)``, in order.
    """
    return [
        item for group in list_equivalence_sets(statement) for item in group
    ]


def list_equivalence_sets(statement: Base) -> list[list[Base]]:
    """List each set of objects that an EQUIVALENCE makes share storage."""
    _keyword, sets = statement.items
    return [
        [equivalence.items[0], *list_children(equivalence.items[1])]
        for equivalence in list_children(sets)
    ]


class NamelistGroup(NamedTuple):
    """A group of a NAMELIST statement and the nodes of its objects."""

    name: str
    objects: list[Base]


def list_namelist_groups(statement: Base) -> list[NamelistGroup]:
    """
    List the groups of a NAMELIST statement: ``settings`` with ``k`` and
    ``x`` for ``namelist /settings/ k, x``.
    """
    return [
        NamelistGroup(str(group).lower(), list(list_children(objects)))
        for group, objects in statement.items
    ]


class EntryNames(NamedTuple):
    """
    The lower-case names that an ENTRY statement gives: ``e``, ``["b"]`` and
    ``z`` for ``entry e(b) result(z)``.
    """

    name: str
    dummy_arguments: list[str]

    # None without a RESULT clause.
    result: str | None


def get_entry_names(statement: Base) -> EntryNames:
    """Read the names that an ENTRY statement gives (see ``EntryNames``)."""
    name, dummies, suffix = statement.items
    return EntryNames(
        str(name).lower(),
        [str(item).lower() for item in list_children(dummies)],
        str(require_part(suffix, "Name")).lower()
        if kind_of(suffix) == "Suffix"
        else None,
    )


def list_enumerators(definition: Base) -> list[str]:
    """
    List the lower-case names of the enumerators of an ENUM definition:
    ``["red", "green"]`` for ``enumerator :: red = 1, green``.
    """
    found: list[str] = []
    for statement in list_children(definition):
        if kind_of(statement) != "Enumerator_Def_Stmt":
            continue

        _keyword, listed = statement.items
        enumerators = (
            list_children(listed)
            if kind_of(listed) == "Enumerator_List"
            else [listed]
        )

        # An enumerator with a value is its name, ``=`` and the value.
        found += [
            str(
                require_part(item, "Name")
                if kind_of(item) == "Enumerator"
                else item
            ).lower()
            for item in enumerators
        ]
    return found


def list_data_objects(statement: Base) -> list[Base]:
    """
    List the objects that a DATA statement gives values, those of its implied
    DO loops too: ``k`` and ``b(i)`` for
    ``data k /n/, (b(i), i = 1, n) /n*1.0/``.
    """
    objects = [
        item
        for data_set in list_children(statement)
        for item in list_children(data_set.data_stmt_object_list)
    ]
    found: list[Base] = []
    while objects:
        item = objects.pop(0)
        if kind_of(item) == "Data_Implied_Do":
            objects[:0] = list_children(item.data_i_do_object_list)
        else:
            found.append(item)
    return found


def list_dummy_argument_names(statement: Base) -> list[str]:
    """
    List the lower-case names of the **Dummy arguments** that a
    ``Subroutine_Stmt`` or ``Function_Stmt`` gives: ``["arr", "val"]`` for
    ``subroutine scale(Arr, val)``.
    """
    return [str(item).lower() for item in list_children(statement.items[2])]


def list_written_in(node: Base) -> Iterator[Base]:
    """
    List the functions and subroutines written in a module or a routine,
    after its CONTAINS.
    """
    for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part"):
        for item in list_children(find_part(node, part)):
            if kind_of(item) in {
                "Function_Subprogram",
                "Subroutine_Subprogram",
            }:
                yield item


def get_generic_name(block: Base, *, operations: bool = False) -> str | None:
    """
    Read the lower-case generic name of an interface block.

    ``step`` for ``interface step``; None for an abstract or nameless block,
    and for one that defines an operator or assignment unless ``operations``
    asks for those too, such as ``assignment(=)``.
    """
    generic = require_part(block, "Interface_Stmt").items[0]
    if (
        kind_of(generic) == "Name"
        or operations
        and kind_of(generic) == "Generic_Spec"
    ):
        return str(generic).lower()
    return None


def list_procedure_statement_names(statement: Base) -> list[str]:
    """
    List the lower-case names that a PROCEDURE statement of an interface block
    lists: ``["add_ints", "add_reals"]`` for
    ``module procedure add_ints, add_reals``.
    """
    return [str(item).lower() for item in list_children(statement.items[0])]


class SpecificBinding(NamedTuple):
    """
    A binding of a derived type to one routine:
    ``procedure, pass(self) :: grow => grow_list``.
    """

    # The lower-case name of the binding: ``grow``.
    name: str

    # The lower-case name of the routine it binds, or of its interface where
    # it is deferred: ``grow_list``.
    routine: str

    # Its attributes in lower case and without blanks: ``["pass(self)"]``.
    attributes: list[str]


def read_specific_binding(binding: Base) -> SpecificBinding:
    """Read a ``Specific_Binding`` of a derived type."""
    name = str(binding.items[3]).lower()
    routine = binding.items[4]
    attributes = binding.items[1]
    return SpecificBinding(
        name,
        name if routine is None else str(routine).lower(),
        [
            re.sub(r"\s+", "", str(item)).lower()
            for item in list_children(attributes)
        ],
    )


class GenericBinding(NamedTuple):
    """
    A generic binding of a derived type: ``generic :: operator(+) => add``.
    """

    # Its generic spec as written: ``operator(+)``, or a generic name.
    spec: str

    # The lower-case names of the bindings it stands for: ``["add"]``.
    bindings: list[str]


def read_generic_binding(binding: Base) -> GenericBinding:
    """Read a ``Generic_Binding`` of a derived type."""
    names = binding.items[2]
    return GenericBinding(
        str(binding.items[1]),
        [
            str(item).lower()
            for item in (
                list_children(names) if kind_of(names) != "Name" else [names]
            )
        ],
    )


class CommonBlock(NamedTuple):
    """A COMMON block with its lower-case name, empty for blank COMMON."""

    name: str
    objects: list[Base]


def list_common_blocks(statement: Base) -> list[CommonBlock]:
    """List each block and its objects in a COMMON statement."""
    return [
        CommonBlock(
            "" if block is None else str(block).lower(),
            list(list_children(objects)),
        )
        for block, objects in statement.items[0]
    ]


def get_array_specs(statement: Base) -> dict[str, Base | None]:
    """
    Read the lower-case names that a DIMENSION, ALLOCATABLE, TARGET, POINTER
    or COMMON statement names, each with the array spec it gives, or None.

    ``{"c": 4, "q": None}`` for ``common /work/ c(4), q``.
    """
    entities = (
        [
            entity
            for block in list_common_blocks(statement)
            for entity in block.objects
        ]
        if kind_of(statement) == "Common_Stmt"
        else list_children(statement.items[-1])
    )
    specs: dict[str, Base | None] = {}
    for entity in entities:
        # A name alone, or a name and its array spec: in a tuple for a
        # DIMENSION statement, else in a node.
        name, spec = (
            (entity, None)
            if kind_of(entity) == "Name"
            else list_children(entity)[:2]
        )
        specs[str(name).lower()] = spec
    return specs


def _inherit_declarations(header: Base) -> Iterator[Base]:
    """
    Keep declarations of the dummy arguments and function result.

    Other names in the interface are local to it. In ``integer :: x, mode``
    with dummy argument ``x``, the body can still see its host's ``mode``.
    """
    names = set(list_dummy_argument_names(header))
    if kind_of(header) == "Function_Stmt":
        names.add(get_result_name(header))

    specification = find_part(get_parent(header), "Specification_Part")
    for statement in list_children(specification):
        kind = kind_of(statement)
        if kind in {
            "Type_Declaration_Stmt",
            "Procedure_Declaration_Stmt",
            "External_Stmt",
        }:
            declared = list_declared_names(statement)
        elif kind in {"Intent_Stmt", "Value_Stmt", "Optional_Stmt"}:
            declared = list_entity_names(statement)
        elif kind in {
            "Dimension_Stmt",
            "Pointer_Stmt",
            "Target_Stmt",
            "Allocatable_Stmt",
        }:
            declared = list(get_array_specs(statement))
        else:
            continue

        if names.isdisjoint(declared):
            continue

        if names.issuperset(declared):
            yield statement
            continue

        # Each of these statements ends with the entities it declares.
        *prefix, entities = statement.items
        kept = [
            entity
            for name, entity in zip(
                declared, list_children(entities), strict=True
            )
            if name in names
        ]
        if isinstance(entities, list):
            selected = kept
        else:
            selected = copy(entities)
            selected.items = tuple(kept)

        inherited = copy(statement)
        inherited.items = (*prefix, selected)
        yield inherited


def join_module_routine(opening: Base, header: Base) -> Base:
    """
    Read a separate body with the **Header** of its declaring interface.

    This view is for analysis only. Statements keep their original parents
    and source lines in the two shared trees.
    """
    body = get_parent(opening)
    routine = object.__new__(
        Function_Subprogram
        if kind_of(header) == "Function_Stmt"
        else Subroutine_Subprogram
    )
    routine.parent = _read_parent(body)
    routine.string = body.string
    routine.item = None
    routine.content = list(body.content)
    start = body.content.index(opening)
    routine.content[start] = header

    inherited = list(_inherit_declarations(header))
    if inherited:
        local = find_part(body, "Specification_Part")
        if local is None:
            specification = copy(
                require_part(get_parent(header), "Specification_Part")
            )
            routine.content.insert(start + 1, specification)
        else:
            specification = copy(local)
            routine.content[body.content.index(local)] = specification

        specification.content = [*inherited, *list_children(local)]
        specification.parent = routine

    return routine


def is_header(node: Base) -> bool:
    """Tell whether a statement opens a routine."""
    return kind_of(node) in _ROUTINE_HEADERS


def find_header(node: Base) -> Base | None:
    """Find the **Header** of a routine or interface body, if present."""
    return next(
        (item for item in list_children(node) if is_header(item)),
        None,
    )


def require_header(node: Base) -> Base:
    """Read the **Header** where the grammar requires one."""
    header = find_header(node)
    if header is None:
        raise ValueError(
            f"A {kind_of(node)} without its SUBROUTINE or FUNCTION statement"
        )
    return header


def get_routine_name(statement: Base, *, lower: bool = True) -> str:
    """
    Get a routine's name from the statement that opens its body.

    For ``subroutine Scale(arr, val)``: ``scale``, or ``Scale`` with
    ``lower=False``.
    """
    name = str(statement.items[1])
    return name.lower() if lower else name


def get_header_suffix(statement: Base) -> Base | None:
    """
    Get what follows dummy arguments in a ``Subroutine_Stmt`` or
    ``Function_Stmt``.

    For ``function f(x) result(y) bind(c)``: ``result(y) bind(c)``, a
    ``Suffix``. For ``function f(x) bind(c)``: ``bind(c)``, a
    ``Language_Binding_Spec``. None where nothing follows.
    """
    return statement.items[3]


def get_result_name(statement: Base) -> str:
    """
    Get a function's lower-case result name from its ``Function_Stmt``.

    For ``function f(x) result(y)``: ``y``. Without a RESULT clause: ``f``,
    also for ``function f(x) bind(c)``.
    """
    suffix = get_header_suffix(statement)

    # Only a header with a RESULT clause has a ``Suffix``.
    if suffix is not None and kind_of(suffix) == "Suffix":
        return str(require_part(suffix, "Name")).lower()
    return get_routine_name(statement)


def has_result_clause(statement: Base) -> bool:
    """
    Tell whether a ``Function_Stmt`` has a RESULT clause.

    True for ``function f(x) result(y)``. False for ``function f(x)`` and
    ``function f(x) bind(c)``, where ``f`` holds the result.
    """
    # Fortran forbids ``result(f)`` in ``function f``.
    return get_result_name(statement) != get_routine_name(statement)


class HeaderBinding(NamedTuple):
    """The BIND clause of a **Header**, such as ``bind(c, name='x')``."""

    # Expression after ``name=``, such as ``'x'`` or ``label``;
    # None for ``bind(c)`` alone.
    name: Base | None


def get_header_binding(statement: Base) -> HeaderBinding | None:
    """
    Get the BIND clause of a ``Subroutine_Stmt`` or ``Function_Stmt``.

    For ``function f(x) bind(c)``: ``HeaderBinding(None)``.
    For ``function f(x) result(r) bind(c, name='x')``:
    ``HeaderBinding`` whose ``name`` is the expression ``'x'``.
    None where the header has no BIND clause.
    """
    suffix = get_header_suffix(statement)
    if suffix is None:
        return None

    binding = (
        suffix
        if kind_of(suffix) == "Language_Binding_Spec"
        else find_part(suffix, "Language_Binding_Spec")
    )
    if binding is None:
        return None

    return HeaderBinding(binding.items[0])


def get_declared_binding(statement: Base) -> HeaderBinding | None:
    """Get the BIND attribute of a Routine declaration, if present."""
    attributes = find_part(statement, "Proc_Attr_Spec_List")
    binding = find_part(attributes, "Language_Binding_Spec")
    return None if binding is None else HeaderBinding(binding.items[0])


def read_label(header: Base) -> str | None:
    """
    Read the binding label that the BIND clause of a **Header** gives:
    ``x`` for ``bind(c, name='x')``, the name in lower case for ``bind(c)``.

    Returns None without a BIND clause, and for a label that no literal
    gives.
    """
    if not is_header(header):
        return None

    binding = get_header_binding(header)
    if binding is None:
        return None
    return read_binding_label(binding, get_routine_name(header))


def read_binding_label(binding: HeaderBinding, name: str) -> str | None:
    """Read the label given by BIND(C) on a Header or declaration."""
    if binding.name is None:
        return name

    if kind_of(binding.name) != "Char_Literal_Constant":
        return None

    literal = re.fullmatch(r"""\s*(['"])(.*)\1\s*""", str(binding.name))
    return None if literal is None else literal[2].strip()


def _get_source_item(node: Base) -> Line | Comment:
    """Get the reader item of a statement or comment from a source."""
    if node.item is None:
        raise ValueError(
            f"A {kind_of(node)} that was not read from a source has no source lines"
        )
    return node.item


def get_item_span(node: Base) -> tuple[int, int]:
    """
    Read the first and last source line of a statement or comment.

    They are the ``item.span`` of a node that was read from a reader. A
    construct has no lines of its own (``routines.read_line_span`` finds them
    from its statements), nor does a node made from a string: both raise
    ``ValueError``.
    """
    return _get_source_item(node).span


def get_source_line(node: Base) -> str:
    """Read the first physical line of a statement or comment, in full."""
    item = _get_source_item(node)
    first, _ = item.span
    return item.reader.source_lines[first - 1]


def list_source_lines(node: Base) -> list[str]:
    """Read every physical line of a statement or comment, in full."""
    item = _get_source_item(node)
    first, last = item.span
    return item.reader.source_lines[first - 1 : last]


def get_first_line(node: object) -> int | None:
    """
    Get the first source line of a statement or comment.
    Return None for constructs with no source lines of their own.
    """
    span = getattr(getattr(node, "item", None), "span", None)
    return span[0] if span else None


def _read_parent(node: Base) -> Base | None:
    """Read the immediate parent, or None at the root of the tree."""
    # An unfiltered fparser walk can also yield strings and None.
    try:
        return node.parent  # pyright: ignore[reportDeprecated]
    except AttributeError:
        return None


def get_parent(node: Base) -> Base:
    """
    Get the node that ``node`` stands in, for a node the grammar puts in one.

    Such a node is a statement of a block or a part of a statement; the whole
    tree, which stands in none, raises ``ValueError``.
    """
    parent = _read_parent(node)
    if parent is None:
        raise ValueError(f"A {kind_of(node)} that stands in nothing")
    return parent


def widen_to_one_line_if(statement: Base) -> Base:
    """
    Widen a statement to the one-line IF that holds it, where one does.

    ``if (c) a = 1`` for its ``a = 1``; any other statement is its own.
    """
    parent = find_parent_of_kind(statement, "If_Stmt")
    return parent if parent is not None else statement


def walk_ancestors(node: Base) -> Iterator[Base]:
    """Walk what a node stands in, from its parent out to the whole tree."""
    while (parent := _read_parent(node)) is not None:
        node = parent
        yield node


class ParentPair(NamedTuple):
    """A node and its immediate parent."""

    child: Base
    parent: Base


def walk_parent_pairs(
    node: Base, top: Base | None = None
) -> Iterator[ParentPair]:
    """
    Yield child and parent pairs from ``node`` out to ``top`` or the whole tree.

    Include the pair reaching ``top``. A walk starting there yields nothing.
    """
    while node is not top and (parent := _read_parent(node)) is not None:
        yield ParentPair(node, parent)
        node = parent


def find_statement_of(node: Base) -> Base:
    """
    Find the statement a node stands in, or is.

    A statement is what was read from source lines of its own. The statement
    after the condition of an IF statement has none: its statement is the IF
    statement. A node that stands in no such statement raises ``ValueError``.
    """
    while getattr(node, "item", None) is None:
        parent = _read_parent(node)
        if parent is None:
            raise ValueError(
                f"A {kind_of(node)} that stands in no statement read from a source"
            )

        node = parent
    return node


def find_parent_begun_by(node: Base, kind: str) -> Base | None:
    """
    Find the parent of the given kind that a node stands first in, or None.

    For ``a`` of ``a(i)`` and the kind ``Part_Ref`` it is ``a(i)``; for ``i``
    it is None.
    """
    parent = find_parent_of_kind(node, kind)
    return parent if parent is not None and parent.items[0] is node else None


def find_parent_of_kind(node: Base, kind: str) -> Base | None:
    """
    Find the parent of a node where it is of the given kind, or None.

    For ``a = 0`` of ``if (c) a = 0`` and the kind ``If_Stmt`` it is the IF
    statement.
    """
    parent = _read_parent(node)
    return parent if parent is not None and kind_of(parent) == kind else None


def find_parent_past(node: Base, kinds: Collection[str]) -> Base | None:
    """
    Find the first node above a node that is of none of ``kinds``, or None.

    For ``i`` of ``a(i, j)`` and the kind ``Section_Subscript_List`` it is
    ``a(i, j)``.
    """
    return next(
        (
            above
            for above in walk_ancestors(node)
            if kind_of(above) not in kinds
        ),
        None,
    )


def is_inside(node: Base, kinds: Collection[str], top: Base) -> bool:
    """
    Tell whether ``node`` stands in a construct of one of ``kinds`` below
    ``top``.
    """
    for _, above in walk_parent_pairs(node):
        if above is top:
            break

        if kind_of(above) in kinds:
            return True
    return False


def find_index_of(nodes: Sequence[Base], node: Base) -> int:
    """
    Find where ``node`` itself stands among ``nodes``.

    Nodes of equal text are equal, and may stand before it. A node that is not
    among them raises ``ValueError``.
    """
    for index, item in enumerate(nodes):
        if item is node:
            return index
    raise ValueError(f"The {kind_of(node)} is not among the nodes")


def get_intrinsic_type_spec(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> tuple[str, int]:
    """
    Read the type and kind that an ``Intrinsic_Type_Spec`` declares.

    ``integer`` gives ``("integer", 4)`` and ``real(8)`` gives ``("real", 8)``,
    as does DOUBLE PRECISION.

    The kind selector is evaluated by ``kinds`` (a scope's ``KindScope``); one
    that cannot be evaluated raises ``CompilationError`` at ``location``.
    Without a selector the kind is the default kind. The selector of a
    CHARACTER gives its length, and its kind only where it names one.
    """
    base = str(spec.items[0]).lower()
    if base in _DOUBLE:
        return _DOUBLE[base], DOUBLE_KIND

    kind = find_kind_selector(spec)
    if kind is None:
        return base, CHARACTER_KIND if base == "character" else DEFAULT_KIND
    return base, kinds.evaluate_constant(kind, location)


def find_kind_selector(spec: Base) -> Base | None:
    """
    Find the expression that selects the kind of an ``Intrinsic_Type_Spec``.

    For ``real(wp)`` and ``real(kind=wp)`` it is ``wp``. Returns None where
    the type spec declares the default kind.

    The selector of a CHARACTER gives its length, and its kind only where it
    names one: ``character(10)`` and ``character*10`` are of the default kind.
    """
    selector = spec.items[1]
    if selector is None or kind_of(selector) == "Length_Selector":
        return None
    return selector.items[1]


def get_header_prefix(header: Base) -> Base | None:
    """
    Read the words that a routine's header has before FUNCTION or SUBROUTINE.

    ``pure elemental`` of ``pure elemental function f(x)``; None without them.
    """
    return header.items[0]


def list_prefix_specs(header: Base) -> set[str]:
    """
    List the prefix specs of a routine's header, in lower case.

    ``{"pure", "elemental"}`` of ``pure elemental function f(x)``; the empty
    set without a prefix.
    """
    return {
        str(item).lower() for item in list_children(get_header_prefix(header))
    }


def is_separate_module_procedure(header: Base) -> bool:
    """
    Tell whether a routine's header has the MODULE prefix: that of a separate
    module procedure, ``module subroutine set()``, whose interface body and
    body each have one.
    """
    return "module" in list_prefix_specs(header)


def is_declared_pure(routine: Base) -> bool:
    """
    Tell whether a routine's header says that it is PURE.

    It says so in that word, or as an ELEMENTAL routine that is not IMPURE:
    ``elemental function f(x)`` does, ``impure elemental function f(x)`` does
    not, and a main program does not either.
    """
    header = find_header(routine)
    if header is None:
        return False

    prefixes = list_prefix_specs(header)
    return "impure" not in prefixes and bool(prefixes & {"pure", "elemental"})


# The literal constants that may give their kind: ``1_ik``, ``0.0_wp``,
# ``.true._lk`` and ``ck_'a'``.
_KINDED_LITERALS = frozenset(
    {
        "Int_Literal_Constant",
        "Signed_Int_Literal_Constant",
        "Real_Literal_Constant",
        "Signed_Real_Literal_Constant",
        "Logical_Literal_Constant",
        "Char_Literal_Constant",
    }
)


def get_literal_kind(node: Base) -> str | None:
    """
    Read the kind that a literal constant gives itself, as written.

    ``wp`` of ``0.0_wp`` and ``8`` of ``1_8``; None for ``1.0d0``, and for a
    node that is no literal constant with a kind.
    """
    if kind_of(node) not in _KINDED_LITERALS:
        return None
    return node.items[1]


def get_label(statement: Base) -> int | None:
    """
    Read the label of a statement: ``10`` of ``10 continue``; None for one
    without a label.
    """
    return getattr(getattr(statement, "item", None), "label", None)


def get_left_construct_name(statement: Base) -> str | None:
    """
    Read, in lower case, the construct name that an EXIT or CYCLE names:
    ``inner`` of ``exit inner``; None for one that names none.
    """
    name = statement.items[1]
    return str(name).lower() if name is not None else None


def get_construct_name(statement: Base) -> str | None:
    """
    Read the name that a statement gives the construct it opens: ``inner`` of
    ``inner: do j = 1, n``; None for one that gives none.
    """
    return getattr(getattr(statement, "item", None), "name", None)
