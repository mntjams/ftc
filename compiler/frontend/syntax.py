"""
The compiler's view of fparser trees: one parser, node kinds and parts, declared
types.

Every pass reads Fortran text through ``parse_fortran``, which keeps the trees
of the texts it read last, and on disk the **Saved trees** of all processes.
The passes of a preparation each walk all the sources of an application and
most leave most sources as they are, so a pass finds most of its trees already
parsed. A tree is shared with other callers and must not be changed.
"""

from __future__ import annotations

import re
import sys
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
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cache
from itertools import dropwhile
from typing import IO, TYPE_CHECKING, Any, NamedTuple, cast, overload

from fparser.common.readfortran import (
    Comment,
    CppDirective,
    FortranFileReader,
    FortranReaderBase,
    FortranStringReader,
    Line,
)
from fparser.two import Fortran2003 as fortran2003
from fparser.two.Fortran2003 import (
    Dummy_Arg_Name_List,  # pyright: ignore[reportAttributeAccessIssue]
    End_Select_Stmt,
    Execution_Part,
    Execution_Part_Construct,
    Internal_Subprogram_Part,
    Main_Program0,
    Module_Stmt,
    Name,
    Program,
    Program_Unit,
    Specification_Part,
    add_comments_includes_directives,
)
from fparser.two.Fortran2008.intrinsics_f08 import Intrinsic_Name
from fparser.two.parser import ParserFactory
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import (
    Base,
    BlockBase,
    EndStmtBase,
    NoMatchError,
    ScopingRegionMixin,
    StmtBase,
    walk,
)

from compiler.frontend.saved_trees import SavedTrees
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
# With this grammar, ``accepted_forms`` can name the form that it refuses.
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


def _match_units(reader: FortranReaderBase) -> tuple[list[Base]]:
    """
    Match all program units of a source, for ``Program``.

    fparser's own rule keeps nothing but the main program where that has no
    PROGRAM statement. This one keeps the other units. The comments and
    INCLUDE lines before such a program belong to it, since an included file
    may declare its variables. Raises ``NoMatchError`` where a unit is no
    valid Fortran.
    """
    content: list[Base] = []
    unnamed = False
    leading: list[Base] = []
    add_comments_includes_directives(leading, reader)
    try:
        while True:
            try:
                unit = Program_Unit(reader)
            except NoMatchError:
                # Only one main program can lack a PROGRAM statement.
                if unnamed:
                    raise

                unnamed = True
                for node in reversed(leading):
                    cast("Any", node).restore_reader(reader)
                leading = []
                unit = Main_Program0(reader)

            # A text of comments alone has no unit.
            content += [*leading, *([unit] if unit else [])]
            leading = []
            add_comments_includes_directives(leading, reader)

            # Stop at the end of the text.
            cast("Any", reader).put_item(reader.next())
    except StopIteration:
        return ([*content, *leading],)


# The statement introducing the associate names of each construct.
ASSOCIATION_HEADERS = {
    "Associate_Construct": "Associate_Stmt",
    "Select_Type_Construct": "Select_Type_Stmt",
}


def get_association_header(construct: Base) -> Base:
    """Read the opening statement, past any leading comments."""
    return require_part(construct, ASSOCIATION_HEADERS[kind_of(construct)])


class Association(NamedTuple):
    """An associate name and the expression it stands for."""

    name: Base
    selector: Base


def list_associations(header: Base) -> list[Association]:
    """Read associations, using the selector itself for SELECT TYPE (x)."""
    if kind_of(header) == "Associate_Stmt":
        _, associations = header.items
        return [
            Association(name, selector)
            for name, _, selector in (
                item.items for item in list_children(associations)
            )
        ]

    name, selector = header.items
    return [Association(selector if name is None else name, selector)]


class _AssociationScope(ScopingRegionMixin):
    """Give each set of associate names its own fparser symbol table."""

    def get_scope_name(self) -> str:
        # Distinguish even unnamed constructs in this parse.
        # The table lives only for the parse and ':' cannot occur in a name.
        return f"associate:{id(self)}"


class Associate_Stmt(fortran2003.Associate_Stmt, _AssociationScope):
    """Open the scope of the aliases after reading their selectors."""


class Select_Type_Stmt(fortran2003.Select_Type_Stmt, _AssociationScope):
    """Open the scope of the type associate."""


# fparser 0.2.5 lacks SELECT RANK.
# With this grammar a source that holds it can be read, and ``accepted_forms``
# can refuse its routine alone.
class Select_Rank_Stmt(StmtBase):
    """Select the rank of a Dummy argument, optionally under another name."""

    @staticmethod
    def match(string: str):
        match = re.fullmatch(r"select\s+rank\s*\((.+)\)", string, re.I)
        return (match[1],) if match else None

    def get_start_name(self) -> str | None:
        return get_construct_name(self)

    def tostr(self) -> str:
        return f"SELECT RANK ({self.items[0]})"


class Select_Rank_Case_Stmt(StmtBase):
    """Open one branch, such as RANK (1), RANK (*) or RANK DEFAULT."""

    @staticmethod
    def match(string: str):
        match = re.fullmatch(
            r"(rank(?:\s+default\b|\s*\(.+\)))\s*(\w+)?", string, re.I
        )
        return (match[1], match[2]) if match else None

    def get_end_name(self) -> str | None:
        return self.items[1]

    def tostr(self) -> str:
        return " ".join(item for item in self.items if item)


class Select_Rank_Construct(BlockBase):
    """Match SELECT RANK and its named or unnamed branches."""

    @staticmethod
    def match(reader: FortranReaderBase):
        return BlockBase.match(
            Select_Rank_Stmt,
            [Select_Rank_Case_Stmt, Execution_Part_Construct],
            End_Select_Stmt,
            reader,
            match_names=True,
            strict_match_names=True,
            match_name_classes=(Select_Rank_Case_Stmt,),
        )


class Declaration_Type_Spec(Base):
    """Match assumed type on a Dummy argument."""

    @staticmethod
    def match(string: str):
        if re.fullmatch(r"type\s*\(\s*\*\s*\)", string, re.I):
            return "TYPE", "*"
        return None

    def tostr(self) -> str:
        return "TYPE(*)"


class Assumed_Rank_Spec(Base):
    """The array spec of an assumed-rank Dummy argument has no axes."""

    @staticmethod
    def match(string: str):
        return () if string == ".." else None

    def tostr(self) -> str:
        return ".."


class Implicit_Stmt(StmtBase):
    """Match the Fortran 2018 list after IMPLICIT NONE."""

    @staticmethod
    def match(string: str):
        match = re.fullmatch(r"implicit\s+none\s*\(([^()]*)\)", string, re.I)
        if match is None:
            return None

        text = match[1].strip().upper()
        specs = [item.strip() for item in text.split(",")] if text else []
        unique = set(specs)
        if unique - {"TYPE", "EXTERNAL"} or len(specs) != len(unique):
            return None
        return (tuple(specs),)

    def get_specifiers(self) -> tuple[str, ...]:
        """Read the specifiers in source order, in upper case."""
        (specifiers,) = self.items
        return specifiers

    def tostr(self) -> str:
        return f"IMPLICIT NONE ({', '.join(self.get_specifiers())})"


class Contiguous_Stmt(StmtBase):
    """Give each listed variable the CONTIGUOUS attribute."""

    @staticmethod
    def match(string: str):
        if match := re.fullmatch(
            r"contiguous\b\s*(?:::)?\s*(.+)", string, re.I
        ):
            return (Dummy_Arg_Name_List(match[1]),)
        return None

    def tostr(self) -> str:
        (names,) = self.items
        return f"CONTIGUOUS :: {names}"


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

        Base.subclasses["Array_Spec"].append(Assumed_Rank_Spec)
        Base.subclasses["Declaration_Type_Spec"].append(Declaration_Type_Spec)
        Base.subclasses["Implicit_Stmt"].append(Implicit_Stmt)

        # fparser flattens the grammar into alternatives for each context.
        for rules in Base.subclasses.values():
            if any(rule.__name__ == "Value_Stmt" for rule in rules):
                rules.append(Contiguous_Stmt)
            if any(rule.__name__ == "Select_Type_Construct" for rule in rules):
                rules.append(Select_Rank_Construct)

        # Without a PROGRAM statement, fparser drops the other units.
        parser.match = staticmethod(_match_units)
        return parser


# The trees that processes share on disk.
# The frame has the code of this module that the process runs, also where the
# file was edited while the process started.
_SAVED_TREES = SavedTrees(__name__, sys._getframe().f_code)

# The trees of the texts read last, by their text; the one used last comes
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
    Parse free-form Fortran text, comments kept, or load its **Saved tree**.

    ``cut_from_module`` is ``run_parser``'s. The tree is the caller's own.
    """
    # Passes build nodes of their own, which takes a parser that is set up.
    # A loaded tree must leave it so too.
    load_parser()

    tree = _SAVED_TREES.load(text, cut_from_module)
    if tree is None:
        tree = run_parser(lambda: open_text_reader(text), cut_from_module)
        _SAVED_TREES.save(text, cut_from_module, tree)
    return tree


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
            item = self._next(ignore_comments)

            # fparser skips one character after => in a generic binding.
            # Supply a space so it keeps the first letter of the name.
            if (
                isinstance(item, Line)
                and "=>" in item.line
                and re.match(
                    r"(?i)generic\s*(?:,\s*(?:public|private)\s*)?::", item.line
                )
            ):
                spaced = re.sub(r"=>(?=\w)", "=> ", item.line, count=1)
                if spaced != item.line:
                    return item.copy(spaced)
            return item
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


def _write_parentheses_pattern(depth: int) -> str:
    """
    Write the pattern of a pair of parentheses that holds other pairs, nested
    up to ``depth`` pairs in all.

    A parenthesis in a character literal counts as text. The pattern matches a
    text in one way only, so that a search over many pairs stays fast.
    """
    pattern = r"(?!)"
    for _ in range(depth):
        pattern = rf"""\((?:[^()'"]|'[^']*'|"[^"]*"|{pattern})*+\)"""
    return pattern


# More than the type spec of a function nests.
_PARENTHESES = _write_parentheses_pattern(8)

# A FUNCTION or SUBROUTINE statement, after the words and type spec before
# the keyword: ``pure real(kind(1d0)) function scale(x)`` gives ``scale``.
# No blank has to follow a parenthesis: ``real(8)function scale(x)``.
_HEADER = re.compile(
    rf"(?:\w+\s*(?:\*\s*(?:\d+|{_PARENTHESES})|{_PARENTHESES})?"
    r"(?:\s+|(?<=\))))*"
    r"(?:function|subroutine)\s+(\w+)"
)

# A statement that ends a unit, a routine or a block: ``end``,
# ``end module flow``, ``endfunction``, ``end interface operator(+)``.
_END = re.compile(
    r"end\s*(?:(?:module|submodule|program|function|subroutine|procedure"
    r"|block\s*data|block|type)(?:\s+\w+)?"
    r"|interface(?:\s+\w+|\s*(?:operator|assignment|read|write)\s*\(.*\))?)?"
)

# A statement that may end a main program without a PROGRAM statement.
# It may have a name, since an included file may hold the PROGRAM statement.
_END_PROGRAM = re.compile(r"end(?:\s*program(?:\s+\w+)?)?")

# An INCLUDE line read as a statement: ``include 'grid.inc'``.
_INCLUDE = re.compile(r"include\s*['\"]")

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
    do not pair up. An END that may be a whole main program needs no pair.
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

        # An INCLUDE line outside every unit does not tell whether a main
        # program begins.
        if not open_blocks and _INCLUDE.match(statement):
            continue

        if _END.fullmatch(statement):
            if open_blocks:
                open_blocks.pop()
            elif not _END_PROGRAM.fullmatch(statement):
                return {}
            continue

        header = _HEADER.match(statement)
        opened = header[1] if header else _read_opened(statement, open_blocks)

        # A main program may begin without a PROGRAM statement.
        # No other unit begins with an INTERFACE statement.
        if not open_blocks and opened in (None, _Block.INTERFACE):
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
        if isinstance(node, _AssociationScope):
            # An alias such as abs => x shadows ABS even when its
            # subscripts would be valid arguments of the intrinsic.
            for association in list_associations(node):
                scope.add_data_symbol(str(association.name), "variable")
            return

        declared = declarations.get(_read_scope_names(scope), _Declarations())
        for routine in declared.routines:
            scope.add_data_symbol(routine, "routine")

        # A generic interface with the name of an intrinsic function extends
        # the intrinsic.
        extends = bool(declared.generics & INTRINSIC_FUNCTIONS)
        top_routine = scope.parent is None and kind_of(node) in _ROUTINE_HEADERS

        if extends or (cut_from_module and top_routine):
            _use_unknown_module(scope)

    # fparser looks up both opening statements in the module directly.
    # Its own rules do not open scopes for these associate names.
    associate, select_type = (
        fortran2003.Associate_Stmt,
        fortran2003.Select_Type_Stmt,
    )
    fortran2003.Associate_Stmt, fortran2003.Select_Type_Stmt = (
        Associate_Stmt,
        Select_Type_Stmt,
    )
    SYMBOL_TABLES.enter_scope = enter_declaring
    try:
        yield
    finally:
        del SYMBOL_TABLES.enter_scope
        fortran2003.Associate_Stmt, fortran2003.Select_Type_Stmt = (
            associate,
            select_type,
        )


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
    of its name cannot take as one to a routine of the module.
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


def kind_of(node: object) -> str:
    """Return the name of a node's syntax class, such as ``Assignment_Stmt``."""
    return type(node).__name__


def list_children(node: NodeOrSequence | None) -> Sequence[Any]:
    """
    List a construct's statements, a statement's items, or the members of a
    tuple or list.

    Empty for anything else.
    """
    if isinstance(node, (tuple, list)):
        return node
    return getattr(node, "content", getattr(node, "items", ())) or ()


@overload
def walk_nodes(node: NodeOrSequence) -> Iterator[Base]: ...


@overload
def walk_nodes[T: Base](
    node: NodeOrSequence, types: type[T] | tuple[type[T], ...]
) -> Iterator[T]: ...


def walk_nodes(
    node: NodeOrSequence, types: type[Base] | tuple[type[Base], ...] = Base
) -> Iterator[Base]:
    """
    Yield syntax nodes in tree order, including nodes in nested lists.

    fparser's walk skips lists such as the bounds and step of an array
    constructor's implied DO.
    """
    if isinstance(node, types):
        yield node
    for child in list_children(node):
        if isinstance(child, (Base, tuple, list)):
            yield from walk_nodes(child, types)


def list_parts(node: NodeOrSequence | None, name: str) -> Iterator[Base]:
    """List all children of a kind, even after a statement function."""
    return (child for child in list_children(node) if kind_of(child) == name)


def find_part(node: NodeOrSequence | None, name: str) -> Base | None:
    """Find the first child of the given kind, or None."""
    return next(list_parts(node, name), None)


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


def list_constructor_values(
    node: Base, *, ignore_conversion: bool = False
) -> Sequence[Base]:
    """Read the values in [x, y]. Keep a type conversion intact by default."""
    listed = node.items[1]
    if ignore_conversion and kind_of(listed) == "Ac_Spec":
        listed = listed.items[1]
        if listed is None:
            return ()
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


def get_condition(statement: Base) -> Base:
    """
    Read the condition of an IF statement, or of the IF or ELSE IF that opens a
    branch: ``n > 0`` of ``if (n > 0) then``.
    """
    return statement.items[0]


def get_conditional_statement(statement: Base) -> Base:
    """
    Read what an IF or WHERE statement runs: ``x = 1`` of ``if (n > 0) x = 1``.
    """
    return statement.items[1]


def get_selector(statement: Base) -> Base:
    """Read what a SELECT CASE statement chooses by: ``k`` of ``(k)``."""
    return statement.items[0]


def list_case_values(statement: Base) -> list[Base] | None:
    """
    List the values and ranges of a CASE statement: ``1`` and ``3:5`` of
    ``case (1, 3:5)``; None for CASE DEFAULT.
    """
    values = statement.items[0].items[0]
    return None if values is None else list(list_children(values))


def get_case_range(value: Base) -> tuple[Base | None, Base | None]:
    """
    Read the bounds of a CASE value: ``1`` and ``3`` of ``1:3``, ``1`` and None
    of ``1:``, and ``1`` twice of the single value ``1``.
    """
    if kind_of(value) != "Case_Value_Range":
        return value, value
    low, high = value.items
    return low, high


def list_parts_past_comments(construct: Base) -> list[Base]:
    """
    List the parts of a construct from its first statement on.

    The parser puts the comments above some constructs into them.
    """
    return list(
        dropwhile(
            lambda part: kind_of(part) == "Comment", list_children(construct)
        )
    )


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


def find_loop_condition(control: Base) -> Base | None:
    """
    Find the condition of the ``Loop_Control`` of a DO WHILE, such as ``k > 0``.
    None for a counted DO.
    """
    return control.items[0]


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


def get_access_spec(statement: Base) -> str:
    """
    Read what a PUBLIC or PRIVATE statement says: ``public`` or ``private``.
    """
    return str(statement.items[0]).lower()


def list_access_names(statement: Base) -> list[str] | None:
    """
    Read names and generic specs in a PUBLIC or PRIVATE statement.

    ``["a", "b"]`` for ``private :: a, b``; None for a bare ``private``.
    """
    named = statement.items[1]
    if named is None:
        return None

    return [
        _read_generic_spec(item)
        for item in walk(named)
        if kind_of(item) in {"Name", "Generic_Spec"}
    ]


def list_attribute_specs(statement: Base) -> list[Base]:
    """
    List the attributes that a declaration gives.

    Reads a type declaration, a PROCEDURE declaration or a derived type's
    TYPE statement.
    """
    attributes = (
        statement.items[0]
        if kind_of(statement) == "Derived_Type_Stmt"
        else statement.items[1]
    )
    return list(list_children(attributes))


def list_attributes(statement: Base) -> list[str]:
    """
    List the attributes that a declaration gives, as written.

    ``["PRIVATE", "POINTER"]`` for ``procedure(shape), private, pointer :: p``
    (see ``list_attribute_specs``).
    """
    return [str(item) for item in list_attribute_specs(statement)]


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


def list_constant_names(statement: Base) -> list[str]:
    """
    List the lower-case names of the named constants that a PARAMETER
    statement defines: ``["m"]`` for ``parameter (m = n + 1)``.
    """
    return list(read_constant_definitions(statement))


def read_constant_definitions(statement: Base) -> dict[str, Base]:
    """Read each name and value defined by a PARAMETER statement."""
    _keyword, definitions = statement.items
    values = {}
    for definition in list_children(definitions):
        name, value = definition.items
        values[str(name).lower()] = value
    return values


def list_implicit_statements(spec: Base | None) -> Iterator[Base]:
    """Yield IMPLICIT statements of this specification, excluding interfaces."""
    for item in list_children(find_part(spec, "Implicit_Part")):
        if kind_of(item) == "Implicit_Stmt":
            yield item


def requires_explicit_external(spec: Base | None) -> bool:
    """Tell whether this specification part requires explicit EXTERNAL."""
    return any(
        isinstance(item, Implicit_Stmt) and "EXTERNAL" in item.get_specifiers()
        for item in list_implicit_statements(spec)
    )


def read_implicit_types(statement: Base) -> dict[str, Base] | None:
    """
    Read the type that an IMPLICIT statement gives each lower-case letter.

    Keep each Type spec for kind resolution where it is written, as for
    ``implicit real(wp) (a-b), integer (i)``. None when implicit typing is
    forbidden, an empty mapping when only EXTERNAL is required.
    """
    if isinstance(statement, Implicit_Stmt):
        return {} if statement.get_specifiers() == ("EXTERNAL",) else None

    (specs,) = statement.items
    if isinstance(specs, str):
        return None

    types: dict[str, Base] = {}
    for spec in list_children(specs):
        dtype, ranges = spec.items
        for first, last in (item.items for item in list_children(ranges)):
            begin, end = ord(first.lower()), ord((last or first).lower())
            types.update((chr(code), dtype) for code in range(begin, end + 1))
    return types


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


def find_entity_length(entity: Base) -> Base | None:
    """Read the length on a CHARACTER entity, such as 3 in label*3."""
    return entity.items[2]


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


def list_shape_axes(shape: Base | None) -> tuple[Base, ...]:
    """Read each dimension, including the final * of an assumed-size array."""
    if shape is not None and kind_of(shape) == "Assumed_Size_Spec":
        return tuple(list_children(shape.items[0])) + (shape,)
    return tuple(list_children(shape))


def find_lower_bound(axis: Base) -> Base | None:
    """Read an explicit lower bound, including the 0 in a(1:n, 0:*)."""
    return (
        axis.items[1] if kind_of(axis) == "Assumed_Size_Spec" else axis.items[0]
    )


def list_entity_names(statement: Base) -> list[str]:
    """
    List the lower-case names that the list of an attribute statement holds
    as names alone, such as SAVE, BIND or INTENT.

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


def get_entry_name(statement: Base) -> str:
    """Read the lower-case name that an ENTRY statement gives."""
    return str(statement.items[0]).lower()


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


# The generic spec of an operator or of assignment, as an interface, a
# binding or a USE statement writes it: ``operator(+)`` or ``assignment(=)``.
_GENERIC_SPEC = re.compile(r"(?i)\b(operator|assignment)\s*\(\s*([^)\s]+)\s*\)")

# The relational operators that have two forms, by the one with dots.
_RELATIONAL = {
    ".eq.": "==",
    ".ne.": "/=",
    ".lt.": "<",
    ".le.": "<=",
    ".gt.": ">",
    ".ge.": ">=",
}


def read_generic_specs(text: str) -> frozenset[str]:
    """
    Read the generic specs of operators and of assignment that a statement
    writes, in lower case and with the symbol of a relational operator:
    ``operator(==)`` for ``interface operator(.EQ.)``.
    """
    return frozenset(
        f"{kind.lower()}({_RELATIONAL.get(symbol.lower(), symbol.lower())})"
        for kind, symbol in _GENERIC_SPEC.findall(text)
    )


def _read_generic_spec(node: Base) -> str:
    """
    Read a name or a generic spec in lower case, with one form for each operator
    (see ``read_generic_specs``).
    """
    text = str(node).lower()
    return next(iter(read_generic_specs(text)), text)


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
        return _read_generic_spec(generic)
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


def get_bound_routine(binding: Base) -> Base:
    """
    Read the name of the routine that a ``Specific_Binding`` binds:
    ``grow_list`` for ``procedure :: grow => grow_list``, ``grow`` for
    ``procedure :: grow``.

    A deferred binding binds none and gives the name of its interface.
    """
    interface, _, _, name, routine = binding.items
    return routine or interface or name


def read_specific_binding(binding: Base) -> SpecificBinding:
    """Read a ``Specific_Binding`` of a derived type."""
    _, attributes, _, name, _ = binding.items
    return SpecificBinding(
        str(name).lower(),
        str(get_bound_routine(binding)).lower(),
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

    # The explicit access, or None to use the type's default.
    access: str | None


def read_generic_binding(binding: Base) -> GenericBinding:
    """Read a ``Generic_Binding`` of a derived type."""
    access, spec, names = binding.items
    return GenericBinding(
        str(spec),
        [
            str(item).lower()
            for item in (
                list_children(names) if kind_of(names) != "Name" else [names]
            )
        ],
        str(access).lower() if access else None,
    )


def get_array_specs(statement: Base) -> dict[str, Base | None]:
    """
    Read the lower-case names and array specs of a separate statement.

    DIMENSION, ALLOCATABLE, TARGET and POINTER list variables directly.
    A Cray POINTER gives the pointee's shape.
    """
    kind = kind_of(statement)
    if kind == "Cray_Pointer_Stmt":
        _keyword, pairs = statement.items
        entities = [pair.items[1] for pair in list_children(pairs)]
    else:
        entities = list_children(statement.items[-1])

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


# Statements that may give Dummy arguments an array specification.
ARRAY_ATTRIBUTES = frozenset(
    {"Dimension_Stmt", "Target_Stmt", "Allocatable_Stmt", "Pointer_Stmt"}
)

_NAME_LIST_ATTRIBUTES = frozenset(
    {
        "Asynchronous_Stmt",
        "Contiguous_Stmt",
        "Intent_Stmt",
        "Optional_Stmt",
        "Value_Stmt",
    }
)


@dataclass
class AttributeStatements:
    """Attributes given separately from the type in one scope."""

    names_by_kind: dict[str, set[str]] = field(default_factory=dict)
    shapes: dict[str, Base] = field(default_factory=dict)
    intents: dict[str, str] = field(default_factory=dict)

    def get_flags(self, name: str) -> frozenset[str]:
        """Read attributes of one variable, such as POINTER and INTENT."""
        return frozenset(
            kind.removesuffix("_Stmt").lower()
            for kind, names in self.names_by_kind.items()
            if name in names
        )

    def get_contiguous_names(self) -> set[str]:
        """Get the names given CONTIGUOUS in this scope."""
        return self.names_by_kind.get("Contiguous_Stmt", set())


def read_intent(node: Base) -> str:
    """
    Read what an INTENT attribute or statement gives: ``in``, ``out`` or
    ``inout``, also for ``INTENT(IN OUT)``.
    """
    given = node.items[1 if kind_of(node) == "Intent_Attr_Spec" else 0]
    return str(given).lower().replace(" ", "")


def read_attribute_entities(statement: Base) -> dict[str, Base | None]:
    """Read each listed name in order and any shape its statement gives."""
    kind = kind_of(statement)
    if kind in ARRAY_ATTRIBUTES:
        return get_array_specs(statement)
    if kind in _NAME_LIST_ATTRIBUTES:
        return dict.fromkeys(list_entity_names(statement))
    return {}


def read_attribute_statements(
    spec: NodeOrSequence | None,
) -> AttributeStatements:
    """Collect attributes and shapes given separately from type declarations."""
    attributes = AttributeStatements()
    for statement in list_children(spec):
        kind = kind_of(statement)
        specs = read_attribute_entities(statement)
        if specs:
            attributes.names_by_kind.setdefault(kind, set()).update(specs)
            if kind == "Intent_Stmt":
                attributes.intents.update(
                    dict.fromkeys(specs, read_intent(statement))
                )
            for name, shape in specs.items():
                if shape is not None and kind_of(shape) != "Assumed_Rank_Spec":
                    attributes.shapes[name] = shape
    return attributes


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


def get_end_name(unit: Base) -> str | None:
    """
    Get the name that the END of a program unit gives, as it is written.

    It is ``Flow`` for ``end module Flow``, and None for a bare ``end``.
    """
    name = unit.content[-1].items[1]
    return None if name is None else str(name)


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


def read_character_literal(value: Base) -> str | None:
    """Read the content of a quoted literal, preserving its blanks."""
    if kind_of(value) != "Char_Literal_Constant":
        return None
    literal, _ = value.items
    quote = literal[0]
    return literal[1:-1].replace(quote * 2, quote)


def read_binding_label(
    binding: HeaderBinding,
    name: str,
    evaluate: Callable[[Base], str | None] = read_character_literal,
) -> str | None:
    """Read the label given by BIND(C) on a Header or declaration."""
    if binding.name is None:
        return name
    value = evaluate(binding.name)
    return None if value is None else value.strip(" ")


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
    base, kind = read_intrinsic_selector(spec)
    return base, kind if isinstance(kind, int) else kinds.evaluate_constant(
        kind, location
    )


class IntrinsicSelector(NamedTuple):
    """An intrinsic type and its implicit kind or written selector."""

    base: str
    kind: int | Base


def read_intrinsic_selector(spec: Base) -> IntrinsicSelector:
    """Read the type and selector before resolving any named constants."""
    base = str(spec.items[0]).lower()
    if base in _DOUBLE:
        return IntrinsicSelector(_DOUBLE[base], DOUBLE_KIND)
    kind = find_kind_selector(spec)

    # The legacy star form gives the size of both parts of a complex.
    if (
        base == "complex"
        and str(spec.items[1]).startswith("*")
        and str(kind).isdigit()
    ):
        return IntrinsicSelector(base, int(str(kind)) // 2)
    if kind is None:
        kind = CHARACTER_KIND if base == "character" else DEFAULT_KIND
    return IntrinsicSelector(base, kind)


def find_character_length(spec: Base) -> Base | None:
    """Read LEN from a CHARACTER type spec with or without a KIND."""
    selector = spec.items[1]
    if selector is None:
        return None
    if kind_of(selector) == "Length_Selector":
        return selector.items[1]
    return selector.items[0]


def find_declared_length(statement: Base, entity: Base) -> Base | None:
    """
    Find the length that a type declaration gives one of its CHARACTER entities.

    3 for ``label`` and 5 for ``name`` in ``character(5) :: label*3, name``.
    Returns None for the default of one.
    """
    length = find_entity_length(entity)
    if length is not None:
        return length
    return find_character_length(require_part(statement, "Intrinsic_Type_Spec"))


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


def find_result_type_spec(header: Base) -> Base | None:
    """
    Find the **Type spec** that a FUNCTION statement gives its result.

    ``REAL(KIND = 8)`` for ``pure real(8) function f(x)``. Returns None for
    one without a type and for a SUBROUTINE statement.
    """
    return next(
        (
            item
            for item in list_children(get_header_prefix(header))
            if kind_of(item) in {"Intrinsic_Type_Spec", "Declaration_Type_Spec"}
        ),
        None,
    )


def list_prefix_specs(header: Base) -> set[str]:
    """
    List the prefix specs of a routine's header, in lower case.

    ``{"pure", "elemental"}`` of ``pure elemental function f(x)``; the empty
    set without a prefix.
    """
    return {
        str(item).lower() for item in list_children(get_header_prefix(header))
    }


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


def is_variable_name(node: Base, non_variable_ids: set[int]) -> bool:
    """Can this Name refer to a variable after excluding syntax-only names?"""
    return kind_of(node) == "Name" and id(node) not in non_variable_ids


def walk_variable_names(node: NodeOrSequence) -> Iterator[Base]:
    """Yield names that can refer to variables in the enclosing scope."""
    other = collect_other_names(node)
    for item in walk_nodes(node):
        if is_variable_name(item, other):
            yield item


class IndexScope(NamedTuple):
    """Indices local to a construct and the parts where they are visible."""

    construct: Base
    indices: list[Base]
    body: Sequence[Base]


def read_index_scope(node: Base) -> IndexScope:
    """
    Read the scope of an array constructor's implied DO or a FORALL header.

    FORALL and DO CONCURRENT share a header.
    The indices are local in the mask and body, but the bounds can
    still refer to variables of the enclosing scope.
    """
    if kind_of(node) == "Ac_Implied_Do":
        values, control = node.items
        return IndexScope(node, [get_counted_variable(control)], [values])

    triplets, mask = node.items
    indices = [get_counted_variable(item) for item in list_children(triplets)]
    construct = next(
        (
            above
            for above in walk_ancestors(node)
            if kind_of(above) == "Forall_Stmt"
            or kind_of(above).endswith("_Construct")
        ),
        node,
    )
    body = list(list_children(construct)[1:]) if construct is not node else []
    if mask is not None:
        body.append(mask)

    return IndexScope(construct, indices, body)


def collect_other_names(node: NodeOrSequence) -> set[int]:
    """
    Collect the ids of the names in ``node`` that are no variables of the
    scope.

    They are components, such as ``x`` in ``p%x`` and in ``p%x => y``, the
    names of type-bound routines, keywords of arguments, explicit aliases,
    local indices and construct names.
    """
    found: set[int] = set()
    for item in walk_nodes(node):
        kind = kind_of(item)
        if kind == "Data_Ref":
            found.update(
                id(
                    get_designator(part)
                    if kind_of(part) == "Part_Ref"
                    else part
                )
                for part in list_reference_parts(item)[1:]
            )
        elif kind in {"Ac_Implied_Do", "Forall_Header"}:
            scope = read_index_scope(item)
            names = {str(index).lower() for index in scope.indices}
            found.update(map(id, scope.indices))
            found.update(
                id(name)
                for name in walk_nodes(scope.body)
                if kind_of(name) == "Name" and str(name).lower() in names
            )
        elif kind in {"Procedure_Designator", "Data_Pointer_Object"}:
            _, _, component = item.items
            found.add(id(component))
        elif (name := find_trailing_name(item)) is not None:
            found.add(id(name))
        elif kind in ASSOCIATION_HEADERS.values():
            # With no explicit alias, the selector itself is still read.
            found.update(
                id(name)
                for name, selector in list_associations(item)
                if name is not selector
            )
        elif kind in KEYWORD_ARGUMENTS:
            keyword, _ = item.items
            found.add(id(keyword))
    return found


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


def find_trailing_name(statement: Base) -> Base | None:
    """Find the optional name after END DO, ELSE, CASE and similar clauses."""
    if isinstance(statement, EndStmtBase) or kind_of(statement) in {
        "Case_Stmt",
        "Cycle_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "Elsewhere_Stmt",
        "Exit_Stmt",
        "Masked_Elsewhere_Stmt",
        "Type_Guard_Stmt",
    }:
        *_, name = statement.items
        return name
    return None
