"""
What the names in a routine stand for: its own declarations, its hosts', and
those of the modules it uses.

The passes that rewrite statements ask whether a name is a scalar or an array,
of which rank, and with which attributes. ``Names`` answers for one routine from
the project's sources; ``Unchanged`` says why something cannot be told, and with
it why a statement stays as it is.
Which scope a name means is the resolver's answer (see
``resolver.Resolver.find_meaning``); this reads the declarations there.
"""

from __future__ import annotations

import re
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
from itertools import dropwhile
from typing import Literal, NamedTuple

from fparser.two.Fortran2003 import Expr
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.kinds import ConstantEvaluator
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    Import,
    NodeCache,
    Origins,
    Resolution,
    Resolver,
    SourceReader,
    Unknown,
    list_brought_from,
    list_constructs_at,
    list_listed_names,
    list_specification_statements,
    read_scope_names,
)
from compiler.frontend.syntax import (
    ARRAY_ATTRIBUTES,
    declares_routine_pointers,
    find_header,
    find_kind_selector,
    find_parent_past,
    find_part,
    find_result_type_spec,
    get_array_specs,
    get_extended_type,
    get_header_prefix,
    get_keyword_argument,
    get_literal_kind,
    get_module_name,
    get_parent,
    get_reference_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_children,
    list_declared_names,
    list_entity_names,
    list_equivalence_objects,
    list_parts,
    list_prefix_specs,
    list_procedure_statement_names,
    parse_alone,
    read_generic_binding,
    read_specific_binding,
    require_part,
    walk_ancestors,
)
from compiler.frontend.uses import UseStatement, read_use_statement
from compiler.source_analysis.openmp_directives import list_threadprivate_names
from compiler.source_analysis.routines import (
    Declaration,
    Routine,
    collect_escaping_names,
    is_module,
    list_dummy_names,
    list_names_in,
    list_written_in,
    locate_routine,
    normalize,
    read_chain_scope_name,
    read_declarations,
    read_header,
    read_routine_name,
    read_separate_attributes,
)

# Intrinsic functions whose result for arrays is the function of each element.
ELEMENTAL = frozenset(
    {
        "abs",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "min",
        "max",
        "mod",
        "modulo",
        "sign",
        "real",
        "dble",
        "int",
        "nint",
        "floor",
        "ceiling",
        "aint",
        "anint",
        "dim",
        "merge",
        "conjg",
        "aimag",
        "cmplx",
        "btest",
        "iand",
        "ior",
        "ieor",
        "not",
        "ishft",
        "ibset",
        "ibclr",
        "ibits",
    }
)

# The fparser classes of the operations that combine their operands element by
# element: of scalars they give a scalar.
ELEMENTWISE_OPERATIONS = frozenset(
    {
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        "Level_4_Expr",
        "And_Operand",
        "Or_Operand",
        "Equiv_Operand",
    }
)

# Statements that give a name a shape or storage outside its type declaration.
ELSEWHERE = ARRAY_ATTRIBUTES | {"Equivalence_Stmt"}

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

# What makes a variable more than storage of one call of its routine, besides
# keeping its value from call to call (see ``Names.keeps_value``).
_LASTING = re.compile(r"\b(allocatable|pointer|target)\b")

# What lets a pointer reach a variable.
_POINTED = re.compile(r"\b(pointer|target)\b")

# The attributes by which code may reach a variable without naming it, as a
# type declaration writes them, and what each makes the variable.
_EXPOSING_ATTRIBUTES = {
    "asynchronous": "ASYNCHRONOUS",
    "bind": "BIND(C)",
}

# One of those attributes in the attributes of a type declaration.
_EXPOSING_ATTRIBUTE = re.compile(rf"\b({'|'.join(_EXPOSING_ATTRIBUTES)})\b")

# The statements that give those attributes, and what each makes the variables
# it names.
_EXPOSING_STATEMENTS = {
    "Asynchronous_Stmt": "ASYNCHRONOUS",
    "Bind_Stmt": "BIND(C)",
}

# The type of an object of a derived type, as a normalized declaration writes
# it, with the name of the type.
DERIVED_TYPE = re.compile(r"(?:type|class)\((\w+)\)")

# An intrinsic type, as a normalized declaration starts with it.
_INTRINSIC_TYPE = re.compile(
    r"(?:integer|real|doubleprecision|complex|doublecomplex|logical|character)"
    r"(?![a-z0-9_])"
)

# The expressions of operations that the sources define, such as ``.twice. x``:
# they call routines that no name in them shows.
DEFINED_OPERATIONS = frozenset({"Expr", "Level_1_Expr"})

# The references that call a function whatever their names are: those that
# cannot be an element, such as ``f()``, ``f(x = 1)`` or ``t%f()``.
CALL_REFERENCES = frozenset({"Structure_Constructor", "Function_Reference"})


class Located(NamedTuple):
    """Where a name is declared, and its declaration."""

    # The module that declares the name.
    # None for a name of the routine or of its hosts.
    module: str | None

    declaration: Declaration


def read_derived_type_name(type_spec: str | None) -> str | None:
    """Read the name from a TYPE or CLASS spec, or None for CLASS(*)."""
    typed = (
        None
        if type_spec is None
        else DERIVED_TYPE.fullmatch(normalize(type_spec))
    )
    return None if typed is None else typed[1]


class Named(NamedTuple):
    """
    What the innermost scope that names a name makes it: where its type
    declaration is, whether it is an array, and its aliasing attributes.
    """

    # The type declaration, and the module that holds it (see ``Located``).
    # None where no type declaration tells what the name is: a routine, a
    # variable that another statement shapes or stores, a dummy argument
    # without one, or a name whose meaning the sources do not show.
    located: Located | None

    is_array: bool

    # The type spec of its type declaration, also where ``located`` is None for
    # a variable that another statement shapes or stores.
    # None where the scope gives it no type declaration.
    type_spec: str | None = None

    # Whether the declaring scope's specifications show all attributes of this
    # variable (False for UNKNOWN and non-variables).
    attributes_known: bool = False

    is_pointer: bool = False
    is_target: bool = False


class Aliasing(NamedTuple):
    """
    Whether any variable among a set of paths is a TARGET or a POINTER.
    """

    target: bool
    pointer: bool


class Reach(Enum):
    """
    What besides a routine's own statements may change a variable while the
    routine runs.
    """

    # Nothing: a named constant, or a dummy argument or a variable of the
    # routine that lives for one call, which no other name shares and no
    # internal routine names.
    NOTHING = "nothing"

    # A call that does not name it: a variable of a module or a host, a saved
    # one, which a call of the routine itself reaches, or one that an internal
    # routine names.
    CALLS = "calls"

    # A call, or another name of its storage: a pointer, a target, a variable
    # in EQUIVALENCE, or one that no type declaration shows.
    ANYTHING = "anything"


class ScopedName(NamedTuple):
    """A name in one scope, distinguished even from identical source text."""

    scope: int
    name: str


class Entity(NamedTuple):
    """
    What a name stands for: the module that declares it and the name it has
    there.

    ``p`` stands for ``Entity("sizes", "nx")`` after
    ``use sizes, only: p => nx``.
    """

    # None for a name of the routine or of its hosts.
    module: str | None

    name: str


class Variable(NamedTuple):
    """
    A variable by the scope that declares it and its name there.

    Two names of one variable give one: ``mode`` of module ``settings`` is
    ``Variable("settings", "mode")`` inside the module and after
    ``use settings, only: m2 => mode``.
    A variable of a **Routine** and one of its host differ, where ``Entity``
    gives both ``module=None``: ``Variable("config::step", "k")`` and
    ``Variable("config::step::inner", "k")``.
    """

    # The lower-case name of the module that declares the variable, or the
    # qualified name of the routine or main program, as
    # ``Routine.qualified`` writes it: ``settings``, ``config::step`` or
    # ``$program::main``.
    scope: str

    name: str


class DerivedType(NamedTuple):
    """
    What a derived type declares of its components, and the lower-case name of
    the type it extends, if any.
    """

    components: dict[str, Declaration]
    parent: str | None

    # A PRIVATE statement inside this type hides its components by default.
    private_components: bool

    definition: Base

    def find_component(self, name: str) -> Declaration | None:
        """Include the implicit scalar component named for the parent."""
        if name == self.parent:
            return Declaration(f"type({name})", "", None, initialized=False)
        return self.components.get(name)

    @property
    def scope(self) -> Base | None:
        """Scope in which the type names its parent and component kinds."""
        return find_parent_past(self.definition, {"Specification_Part"})


class Meaning[Offered: (Declaration, DerivedType)](NamedTuple):
    """
    What a scope means by a name, a declaration or a derived type, and the
    module that holds it.
    """

    # None for a name of the routine or of its hosts.
    module: str | None

    value: Offered


# SAVE or an initializer such as taken => null() keeps a pointer to a routine.
_KEPT_POINTER = re.compile(r"(?i)\bsave\b|=>")


def declaration_keeps_value(
    declared: Declaration,
    *,
    query: Literal["variable", "version", "finalization"],
) -> bool:
    """Tell whether a declaration alone keeps storage between calls.

    Variable analysis conservatively counts every initializer and mention
    of SAVE. Versions can copy named constants. Finalization checks the
    normalized attributes of variables only.
    """
    attributes = declared.attributes
    if query == "variable":
        return declared.initialized or "save" in attributes
    if query == "finalization":
        attributes = normalize(attributes)

    return bool(re.search(r"\bsave\b", attributes)) or (
        declared.initialized and "parameter" not in attributes
    )


def keeps_values(node: Base, automatic: Collection[str] = ()) -> bool:
    """
    Tell whether copying a routine would split storage between calls.

    Include its BLOCKs and initialized pointers to routines, but not the type
    declarations of its internal routines.
    ``automatic`` are the lower-case names of the routine's arrays that are
    saved for their storage alone: no call reads what another wrote.
    """
    scopes = [node]
    for item in walk(node):
        kind = kind_of(item)
        if kind in {"Save_Stmt", "Data_Stmt"} or (
            kind == "Procedure_Declaration_Stmt"
            and _KEPT_POINTER.search(str(item))
        ):
            return True
        if kind == "Block_Construct":
            scopes.append(item)

    return any(
        declaration_keeps_value(declared, query="version")
        for scope in scopes
        for name, declared in read_declarations(scope).items()
        if scope is not node or name not in automatic
    )


class _Scope(NamedTuple):
    """
    What a module, a routine or a BLOCK construct declares and brings.

    Each name that the scope names (see ``resolver.ScopeNames``) is among its
    variables.
    A variable that a statement other than its type declaration shapes or
    stores is None: nothing is told of it.
    One that only a DIMENSION statement shapes has the statement's bounds.
    A name without a type declaration is None too, and so is a name that the
    scope gives a meaning that is no variable, such as a routine.
    """

    # Type declarations before attributes from separate statements.
    declarations: dict[str, Declaration]

    variables: dict[str, Declaration | None]
    imports: list[Import]
    types: dict[str, DerivedType]

    # The name of the module, in lower case.
    # None for a routine or a BLOCK construct.
    module: str | None

    # The names it makes arrays: by a type declaration, or by another statement
    # that gives an array spec, such as ``dimension w(8)``.
    arrays: frozenset[str]
    separate_bounds: Mapping[str, Base]

    # The type spec that the type declaration of each name gives, also of a
    # name that ``variables`` tells nothing of.
    type_specs: dict[str, str]

    # The names that a statement other than a type declaration, DIMENSION or
    # CONTIGUOUS gives an attribute, a value or storage (see
    # ``resolver.ScopeNames``).
    attributed: frozenset[str]

    # Attributes from type declarations and separate statements.
    allocatables: frozenset[str]
    pointers: frozenset[str]
    targets: frozenset[str]

    # Names that the scope gives a meaning other than a variable (routines,
    # interfaces, EXTERNAL statements, PROCEDURE declarations).
    not_variables: frozenset[str]

    # The variables that code may reach without naming them, with what lets
    # it (see ``_read_exposures``).
    exposures: Mapping[str, str]

    # The variables that an EQUIVALENCE statement lists.
    equivalenced: frozenset[str]

    # A main program or a scope with a SAVE statement.
    saves_all: bool

    def names_no_variable(self, name: str) -> bool:
        """Tell whether the scope makes a name a routine or a type."""
        return name in self.not_variables or name in self.types

    def find_type_and_shape(self, name: str) -> Declaration | None:
        """
        Read the type and shape for argument matching only.

        A separate TARGET statement can supply bounds without changing
        the type. For storage decisions, use the stricter variables map.
        """
        if name in self.not_variables:
            return None
        declared = self.declarations.get(name)
        bounds = self.separate_bounds.get(name)
        if declared is not None and bounds is not None:
            return replace(declared, bounds=normalize(bounds))
        return declared

    def keeps_value(self, declared: Declaration) -> bool:
        """Tell whether this scope or declaration keeps the variable."""
        return self.saves_all or declaration_keeps_value(
            declared, query="variable"
        )

    def find_one_call_local(self, name: str) -> Declaration | None:
        """Exclude unknown storage and separate attributes."""
        declared = self.variables.get(name)
        if (
            declared is None
            or name in self.attributed
            or self.keeps_value(declared)
        ):
            return None
        return declared


def compute_once[Key, Value](
    cache: dict[Key, Value],
    key: Key,
    *,
    provisional: Value,
    compute: Callable[[], Value],
) -> Value:
    """
    Compute the value of ``key`` once, and keep it in ``cache``.

    While ``compute`` runs, ``key`` holds ``provisional``: what a computation
    that comes back to the same key gets, through a recursive function or a
    module that uses itself.
    """
    if key not in cache:
        cache[key] = provisional
        cache[key] = compute()
    return cache[key]


class Unchanged(Exception):
    """Why a statement stays as it is."""


def list_subscripts(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return (
        list(listed.items)
        if kind_of(listed) == "Section_Subscript_List"
        else [listed]
    )


def _read_object_name(item: Base) -> str:
    """
    Read the lower-case name of the variable that an object of an EQUIVALENCE
    statement starts from: ``t`` for ``t(1)``.
    """
    return str(
        next(name for name in walk(item) if kind_of(name) == "Name")
    ).lower()


def _join_elsewhere(
    declared: Declaration | None, given: Mapping[str, Base | None]
) -> Declaration | None:
    """
    Join what a type declaration says of a name with what the statements of
    ``ELSEWHERE`` give it.

    A DIMENSION statement alone adds its bounds: ``real :: w`` and
    ``dimension w(8)`` say what ``real :: w(8)`` says.
    Returns None for a name that another statement shapes or stores, and for
    one without a type declaration: nothing is told of it.
    """
    if declared is None or set(given) != {"Dimension_Stmt"}:
        return None

    # A DIMENSION statement gives each name it names an array spec.
    bounds = given["Dimension_Stmt"]
    assert bounds is not None
    return replace(declared, bounds=normalize(bounds))


def is_interoperable_pointer(origins: Origins | None) -> bool:
    """
    Tell whether the meanings of a type name are only ``c_ptr`` or
    ``c_funptr`` of an intrinsic module.
    """
    return (
        origins is not None
        and not (origins.declared or origins.outside or origins.cyclic)
        and origins.intrinsic in ({"c_ptr"}, {"c_funptr"})
    )


def read_derived_types(node: Base) -> dict[str, DerivedType]:
    """
    Read the derived types that a scope defines, by lower-case name.

    They are those its specifications define.
    """
    found: dict[str, DerivedType] = {}
    for definition in list_specification_statements(node):
        if kind_of(definition) != "Derived_Type_Def":
            continue

        statement = require_part(definition, "Derived_Type_Stmt")
        (name,) = list_declared_names(statement)
        found[name] = read_derived_type(definition)
    return found


def read_derived_type(definition: Base) -> DerivedType:
    """Read what one derived type definition declares."""
    return DerivedType(
        read_declarations(definition),
        get_extended_type(require_part(definition, "Derived_Type_Stmt")),
        any(
            kind_of(item) == "Private_Components_Stmt"
            for item in list_children(definition)
        ),
        definition,
    )


def _collect_attributed(
    declared: Mapping[str, Declaration],
    elsewhere: Mapping[str, Mapping[str, Base | None]],
    attribute: str,
    statement_kind: str,
) -> frozenset[str]:
    """
    Collect the names given ``attribute`` by a type declaration or by a
    separate specification statement of kind ``statement_kind``.
    """
    return frozenset(
        {
            name
            for name, declaration in declared.items()
            if attribute in declaration.attributes
        }
        | {name for name, given in elsewhere.items() if statement_kind in given}
    )


def _collect_procedure_pointers(node: Base) -> frozenset[str]:
    """
    Collect the procedure pointers declared in a scope.

    For example, ``gp`` in ``procedure(f_i), pointer :: gp => null()``.
    """
    return frozenset(
        name
        for statement in list_specification_statements(node)
        if declares_routine_pointers(statement)
        for name in list_declared_names(statement)
    )


def _read_exposures(
    node: Base,
    declared: Mapping[str, Declaration],
    equivalenced: Collection[str],
) -> dict[str, str]:
    """
    Read the variables of a scope that code may reach without naming them,
    with what lets it.

    Code that no statement of the sources shows may read or change a variable
    that is ASYNCHRONOUS or BIND(C); its own routine may name its storage
    otherwise where it is in EQUIVALENCE.
    A THREADPRIVATE variable is a copy for each thread, which a statement of
    one thread does not show for the others.
    ``{"mode": "ASYNCHRONOUS", "k": "in EQUIVALENCE"}`` for
    ``integer, asynchronous :: mode`` and ``equivalence (k, l)``.
    ``declared`` are the scope's type declarations, and ``equivalenced`` the
    variables in EQUIVALENCE.
    """
    found = dict.fromkeys(equivalenced, "in EQUIVALENCE") | {
        name: _EXPOSING_ATTRIBUTES[match[1]]
        for name, declaration in declared.items()
        if (match := _EXPOSING_ATTRIBUTE.search(declaration.attributes))
    }

    for part in list_parts(node, "Specification_Part"):
        found.update(
            dict.fromkeys(list_threadprivate_names(part), "THREADPRIVATE")
        )
    for statement in list_specification_statements(node):
        exposure = _EXPOSING_STATEMENTS.get(kind_of(statement))
        if exposure is not None:
            found.update(dict.fromkeys(list_entity_names(statement), exposure))
    return found


def _read_scope(node: Base) -> _Scope:
    """
    Read what a module, a routine or a BLOCK construct declares and brings.
    """
    names = read_scope_names(node)
    declared = read_declarations(node)
    elsewhere = read_separate_attributes(
        list_specification_statements(node), ELSEWHERE
    )
    equivalenced = frozenset(
        _read_object_name(item)
        for statement in list_specification_statements(node)
        if kind_of(statement) == "Equivalence_Stmt"
        for item in list_equivalence_objects(statement)
    )
    separate_bounds = {
        name: bounds
        for name, given in elsewhere.items()
        for bounds in given.values()
        if bounds is not None
    }
    return _Scope(
        saves_all=kind_of(node) == "Main_Program"
        or any(
            kind_of(item) == "Save_Stmt"
            for item in list_specification_statements(node)
        ),
        declarations=declared,
        variables={
            **dict.fromkeys(names.named),
            **declared,
            **{
                name: _join_elsewhere(declared.get(name), given)
                for name, given in elsewhere.items()
            },
            **dict.fromkeys(names.not_variables),
        },
        imports=names.imports,
        types=read_derived_types(node),
        module=get_module_name(node) if kind_of(node) == "Module" else None,
        arrays=frozenset(
            {
                name
                for name, declaration in declared.items()
                if declaration.bounds is not None
            }
            | separate_bounds.keys()
        ),
        separate_bounds=separate_bounds,
        type_specs={
            name: declaration.dtype for name, declaration in declared.items()
        },
        attributed=names.attributed,
        allocatables=_collect_attributed(
            declared, elsewhere, "allocatable", "Allocatable_Stmt"
        ),
        pointers=_collect_attributed(
            declared, elsewhere, "pointer", "Pointer_Stmt"
        )
        | _collect_procedure_pointers(node),
        targets=_collect_attributed(
            declared, elsewhere, "target", "Target_Stmt"
        ),
        not_variables=names.not_variables,
        exposures=_read_exposures(node, declared, equivalenced),
        equivalenced=equivalenced,
    )


# What each scope declares and brings.
_SCOPES = SourceReader(_read_scope)


def read_scope(node: Base) -> _Scope:
    """Read what a scope declares and brings."""
    return _SCOPES.read(node)


# The generic spec of a defined assignment.
ASSIGNMENT = "assignment(=)"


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


def list_specific_names(block: Base) -> Iterator[str]:
    """
    List the names of the routines of an interface block: those that its
    PROCEDURE statements list, and those of its interface bodies.
    """
    for item in list_children(block):
        if kind_of(item) == "Procedure_Stmt":
            yield from list_procedure_statement_names(item)
        elif (header := find_header(item)) is not None:
            yield get_routine_name(header)


class Redefinitions(NamedTuple):
    """
    What may run, in a scope, a routine that no name shows: the generic
    interface of an intrinsic operator or of assignment, or a module that the
    sources do not hold.
    """

    # The operators and assignment, by their generic specs (see
    # ``read_generic_specs``): ``operator(+)``, ``assignment(=)``.
    specs: frozenset[str] = frozenset()

    # Whether a module that the sources do not hold may give an operator,
    # assignment or finalization a routine.
    outside: bool = False

    # The ranks of the left sides without a derived type that the routines of
    # assignment take, None where one may take any.
    assigned_ranks: frozenset[int | None] = frozenset()

    def may_run(self) -> bool:
        """Tell whether a routine that no name shows may run."""
        return bool(self.specs) or self.outside

    def join(self, other: Redefinitions) -> Redefinitions:
        """Join what may run here and what may run by ``other``."""
        return Redefinitions(
            self.specs | other.specs,
            self.outside or other.outside,
            self.assigned_ranks | other.assigned_ranks,
        )


_ANY_RANK: frozenset[int | None] = frozenset({None})

# What a module that uses itself, on the way, is taken to redefine.
_ANY_REDEFINITION = Redefinitions(outside=True)


class _ExposedImport(NamedTuple):
    """An imported variable and the attribute added along a USE path."""

    origin: Declared
    exposure: str


class Modules:
    """
    What the modules of a project declare, read from their sources when a name
    is looked for.

    ``resolver`` decides what a name means; this reads the declarations of
    what it means.
    """

    def __init__(self, resolver: Resolver):
        self.resolver = resolver

        # The INTEGER constants of the scopes.
        self.constants = ConstantEvaluator(resolver)

        # The names of each routine asked about by its node.
        self._names = NodeCache(lambda node: Names(locate_routine(node), self))

        self._exposed_imports = NodeCache(self._read_exposed_imports)
        self._exposed_exports: dict[
            tuple[str, str], dict[str, _ExposedImport]
        ] = {}

        # What each routine, by its node, and each module, by its name, the
        # nature of its USE statement and whether it is accessible, may give an
        # operator, assignment or finalization a routine.
        self._redefining: dict[int, Redefinitions] = {}
        self._blocks_redefining = NodeCache(
            lambda block: self._redefines(block, accessible=True)
        )
        self._modules_redefining: dict[
            tuple[str, str, bool], Redefinitions
        ] = {}

    @classmethod
    def read(cls, own: str, others: Sequence[str]) -> Modules:
        """
        Make the reader of the modules that the source at hand, ``own``, and
        the project's others hold.
        """
        return cls(Resolver.read((own, *others)))

    def find_module(self, module: str) -> Base | None:
        """
        Find the node of ``module`` in the project's sources.

        Returns None for a module that no source of the project holds.
        """
        return self.resolver.find_module(module)

    def read_scope(self, node: Base) -> _Scope:
        """Read what a scope declares and brings."""
        return read_scope(node)

    def read_names(self, node: Base) -> Names:
        """Read the names of a routine of the sources by its node."""
        return self._names.read(node)

    def read_declaring(self, found: Declared) -> _Scope:
        """
        Read what the scope declares and brings where the resolver found a
        name declared.
        """
        return self.read_scope(self.resolver.find_declaring_node(found))

    def find_import_exposure(
        self, scopes: Sequence[Base], imported_at: int, found: Declared
    ) -> str | None:
        """Find attributes added to any visible name of this import."""
        for index, node in enumerate(scopes):
            # A host alias must be visible where this name is imported.
            # From there the name carries the attribute itself.
            inner = scopes[imported_at:index]
            imports = self._exposed_imports.read(node)
            for alias, variable in imports.items():
                if (
                    variable.origin == found
                    and self.resolver.find_meaning(inner, alias) is None
                ):
                    return variable.exposure

            # ASYNCHRONOUS can name a host variable without a local USE.
            names = read_scope_names(node)
            for alias in names.undecided:
                if self.resolver.find_brought(names.imports, alias) is not None:
                    continue

                hosts = scopes[index + 1 :]
                origin = self.resolver.find_visible_declaration(hosts, alias)
                if (
                    origin == found
                    and self.resolver.find_meaning(inner, alias) is None
                ):
                    return self.read_scope(node).exposures[alias]
        return None

    def _read_exposed_imports(self, node: Base) -> dict[str, _ExposedImport]:
        """Collect attributes added to imports here or in a used module."""
        names = read_scope_names(node)
        exposed: dict[str, _ExposedImport] = {}
        for alias in names.undecided:
            origin = self.resolver.find_brought(names.imports, alias)
            if isinstance(origin, Declared):
                exposed[alias] = _ExposedImport(
                    origin, self.read_scope(node).exposures[alias]
                )

        sources = {}
        candidates: set[str] = set()
        for used in names.imports:
            exports = self._read_exposed_exports(used)
            if exports:
                sources[used.module, used.nature] = exports
                candidates.update(used.names)
                if not used.only:
                    candidates.update(exports)

        # A rename can exclude a name from another USE of the same module.
        for alias in candidates:
            for brought in list_brought_from(names.imports, alias):
                offered = sources.get((brought.module, brought.nature))
                if offered and brought.original_name in offered:
                    exposed[alias] = offered[brought.original_name]
        return exposed

    def _read_exposed_exports(self, used: Import) -> dict[str, _ExposedImport]:
        """Pass added attributes on under every public name of the import."""

        def read_exports() -> dict[str, _ExposedImport]:
            node = self.resolver.find_used(used)
            if node is None:
                return {}

            exposed = self._exposed_imports.read(node)
            if not exposed:
                return {}

            # A second path may bring the same variable by its original
            # name or by a rename anywhere along that path.
            origins = {
                variable.origin: variable for variable in exposed.values()
            }
            aliases = self.resolver.list_offered(
                used.module, local=lambda _: ()
            )
            candidates = aliases | {origin.name for origin in origins}
            exports = {
                name: variable
                for name, variable in exposed.items()
                if self.resolver.is_exported(used.module, name)
            }
            for alias in candidates:
                if self.resolver.is_exported(used.module, alias):
                    origin = self.resolver.find_within(used.module, alias)
                    if isinstance(origin, Declared) and origin in origins:
                        exports[alias] = origins[origin]
            return exports

        return compute_once(
            self._exposed_exports,
            (used.module, used.nature),
            provisional={},
            compute=read_exports,
        )

    def may_redefine(self, routine: Routine) -> bool:
        """
        Tell whether a routine that no name shows may be called in ``routine``
        (see ``read_redefinitions``).
        """
        return self.read_redefinitions(routine).may_run()

    def read_redefinitions(self, routine: Routine) -> Redefinitions:
        """
        Read what may call, in ``routine``, a routine that no name shows.

        An intrinsic operator or an assignment may call one where a generic
        interface for it is accessible: defined in the routine or a host, or
        brought by their USE statements.
        A derived type binds such an interface wherever its objects are, so a
        binding in any module used on the way counts too, and so does a module
        that the sources do not hold.
        """
        key = id(routine.node)
        if key not in self._redefining:
            redefinitions = Redefinitions()
            for node in (routine.node, *routine.hosts):
                redefinitions = redefinitions.join(
                    self._redefines(node, accessible=True)
                )
            self._redefining[key] = redefinitions
        return self._redefining[key]

    def read_redefinitions_at(
        self, routine: Routine, at: Base
    ) -> Redefinitions:
        """
        Read what may call, at a node of ``routine``, a routine that no name
        shows, also by the BLOCK constructs around the node.
        """
        redefinitions = self.read_redefinitions(routine)
        for construct in list_constructs_at(at):
            redefinitions = redefinitions.join(
                self.read_redefinitions_in(construct)
            )
        return redefinitions

    def read_redefinitions_in(self, block: Base) -> Redefinitions:
        """
        Read what may call, in a BLOCK construct, a routine that no name shows,
        by what the construct itself declares and brings (see
        ``read_redefinitions``).
        """
        return self._blocks_redefining.read(block)

    def _redefines(self, node: Base, accessible: bool) -> Redefinitions:
        """
        Read what a scope gives an operator, assignment or finalization a
        routine.

        It does by a binding of a derived type it defines, by a generic
        interface for an operator or assignment, or through a module it uses.
        Where the scope is not ``accessible`` from the one asked about, only the
        bindings of derived types count.
        """
        redefinitions = Redefinitions()
        for item in walk(list(list_parts(node, "Specification_Part"))):
            kind = kind_of(item)
            if kind == "Use_Stmt":
                statement = read_use_statement(item)
                only = statement.only
                if accessible and only:
                    redefinitions = redefinitions.join(
                        self._read_specs(item, node)
                    )
                redefinitions = redefinitions.join(
                    self._module_redefines(statement, accessible and not only)
                )
            elif kind == "Generic_Binding" or (
                kind == "Interface_Stmt" and accessible
            ):
                redefinitions = redefinitions.join(self._read_specs(item, node))
        return redefinitions

    def _read_specs(self, statement: Base, scope: Base) -> Redefinitions:
        """Read the generic specs that a statement of ``scope`` writes."""
        specs = read_generic_specs(str(statement))
        if ASSIGNMENT not in specs:
            return Redefinitions(specs)

        ranks = _ANY_RANK
        if kind_of(statement) == "Interface_Stmt":
            ranks = self._read_assigned_ranks(get_parent(statement), scope)
        return Redefinitions(specs, assigned_ranks=ranks)

    def _read_assigned_ranks(
        self, interface: Base, scope: Base
    ) -> frozenset[int | None]:
        """
        Read the ranks of the left sides that the routines of an interface of
        ``scope`` take (see ``Redefinitions.assigned_ranks``).
        """
        written = {
            read_routine_name(routine): routine
            for routine in list_written_in(scope)
        }
        ranks: set[int | None] = set()
        for name in list_specific_names(interface):
            routine = written.get(name)
            if routine is None:
                return _ANY_RANK

            left, *_ = list_dummy_names(routine)
            declared = self.read_scope(routine).variables.get(left)
            if declared is None:
                return _ANY_RANK

            if DERIVED_TYPE.fullmatch(normalize(declared.dtype)) is None:
                elemental = "elemental" in list_prefix_specs(
                    read_header(routine)
                )
                ranks.add(None if elemental else declared.rank)
        return frozenset(ranks)

    def _module_redefines(
        self, used: UseStatement, accessible: bool
    ) -> Redefinitions:
        """
        Read what the module of a USE statement gives an operator, an
        assignment or a finalization a routine.
        """

        def read_redefines() -> Redefinitions:
            node = self.resolver.find_used(used)
            if node is None:
                return Redefinitions(
                    outside=self.resolver.may_bring_any_name(used)
                )

            return self._redefines(node, accessible)

        # A module that uses itself, on the way, is taken to.
        return compute_once(
            self._modules_redefining,
            (used.module, used.nature, accessible),
            provisional=_ANY_REDEFINITION,
            compute=read_redefines,
        )

    def read_meaning[Offered: (Declaration, DerivedType)](
        self,
        found: Declared,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
    ) -> Meaning[Offered] | Unknown | None:
        """
        Find the declaration or the derived type in ``table`` of what the
        resolver found.

        ``table`` gives the variables or the derived types of a scope.
        Returns None where the scope declares the name as no such thing, and
        UNKNOWN for a variable of which its type declaration does not tell all
        (see ``_Scope.variables``).
        """
        scope = self.read_declaring(found)
        offered = table(scope)
        value = offered.get(found.name)
        if value is not None:
            return Meaning(found.module, value)
        return (
            UNKNOWN
            if found.name in offered and not scope.names_no_variable(found.name)
            else None
        )

    def find_within[Offered: (Declaration, DerivedType)](
        self,
        module: str,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        *,
        type_name: bool = False,
    ) -> Meaning[Offered] | Unknown | None:
        """
        Find what ``module`` itself means by ``name`` in ``table``, public or
        not: what it declares, or what its USE statements bring.

        ``table`` gives the variables or the derived types of a module, and
        ``type_name`` tells which (see ``resolver.Resolver.find_in_scope``).
        Returns None where it means no such thing, and UNKNOWN where the
        sources do not show it.
        """
        found = self.resolver.find_within(module, name, type_name=type_name)
        return (
            self.read_meaning(found, table)
            if isinstance(found, Declared)
            else found
        )

    def find_variable_within(
        self, module: str, name: str
    ) -> Entity | Unknown | None:
        """
        Find the variable of a module that ``name`` means in ``module`` itself.

        It is one that the module declares, or one that its USE statements
        bring, as ``Names.find_module_variable`` finds in a routine.
        Returns None where it means no variable, and UNKNOWN where the sources
        do not tell all of it.
        """
        found = self.resolver.find_within(module, name)
        if not isinstance(found, Declared):
            return found
        if found.module == module:
            meant = self.read_meaning(found, lambda offer: offer.variables)
            if not isinstance(meant, Meaning):
                return meant
        return Entity(found.module, found.name)


def list_entry_specifications(node: Base) -> Iterator[Base]:
    """Yield parts that can evaluate bounds or lengths on routine entry."""
    header = find_part(node, "Function_Stmt")
    if header is not None:
        prefix = get_header_prefix(header)
        if prefix is not None:
            yield prefix

    for statement in list_specification_statements(node):
        kind = kind_of(statement)
        if kind == "Type_Declaration_Stmt":
            yield statement
        elif kind in ARRAY_ATTRIBUTES:
            # fparser's walk skips the list of DIMENSION bounds.
            for shape in get_array_specs(statement).values():
                if shape is not None:
                    yield shape


def list_path_parts(reference: Base) -> Sequence[Base]:
    """
    List the parts of a reference, which ``read_path`` names in their order:
    ``objects(i)`` and ``a`` for ``objects(i)%a``.
    """
    return (
        list_children(reference)
        if kind_of(reference) == "Data_Ref"
        else [reference]
    )


def read_path(reference: Base) -> list[str] | None:
    """
    Read the lower-case names of a variable and of the components that a
    reference selects of it: ``["objects", "a"]`` for ``objects(i)%a``,
    ``["a"]`` for ``a`` and for ``a(i)``.

    Returns None where a part is neither a name nor one with subscripts.
    """
    parts = list_path_parts(reference)
    if any(kind_of(part) not in {"Name", "Part_Ref"} for part in parts):
        return None

    return [
        get_reference_name(part)
        if kind_of(part) == "Part_Ref"
        else str(part).lower()
        for part in parts
    ]


def read_scope_name(
    found: Declared,
    resolver: Resolver,
    chain: Sequence[Base],
    qualified: str,
    *,
    name_construct_after_routine: bool = False,
) -> str:
    """
    Read the name of the scope where the resolver found a name, asked in the
    scopes ``chain`` of the routine ``qualified``.

    It is the name of a module, or the qualified name of the routine or of a
    host (see ``Variable``).

    ``config::step`` for a local of ``step`` found in its internal routine
    ``config::step::inner``.
    Raises ``ValueError`` for a scope that is none of these, such as a
    construct, unless naming it after its routine.
    """
    if found.module is not None:
        return found.module

    node = resolver.find_declaring_node(found)
    if kind_of(node) == "Module":
        return get_module_name(node)

    if name_construct_after_routine and found.is_in_construct():
        return qualified

    for place, scope in enumerate(chain):
        if scope is node:
            return read_chain_scope_name(chain, qualified, place)
    raise ValueError(f"Expected {found.name} to be named in a routine")


def list_kind_names(selector: Base) -> list[str]:
    """
    List the lower-case names that a kind selector reads.

    ``wp`` for ``wp``, and for ``kind(0.0_wp)``, whose literal constant gives
    its kind by that name; none for ``selected_real_kind(p=15)``, whose ``p``
    names an argument.
    """
    literal_kind = get_literal_kind(selector)
    if literal_kind is not None:
        return [] if literal_kind.isdigit() else [literal_kind.lower()]

    keyword = get_keyword_argument(selector)
    if keyword is not None:
        return list_kind_names(keyword.value)

    if kind_of(selector) in {"Name", "Data_Ref"}:
        return list_names_in(selector)

    return [
        name
        for child in list_children(selector)
        if isinstance(child, Base)
        for name in list_kind_names(child)
    ]


class Component[Owner](NamedTuple):
    """A component declaration and the type or scope that gives it meaning."""

    declaration: Declaration
    owner: Owner


@dataclass(eq=False)
class VisibleNames:
    """
    The names that a place of a unit or a routine sees.
    """

    chain: tuple[Base, ...]
    qualified: str
    modules: Modules

    # The constructs around the place that give names a meaning of their own,
    # innermost first (see ``resolver.list_constructs_at``).
    blocks: tuple[Base, ...] = ()

    @property
    def innermost(self) -> Base:
        """The construct around the place, if any, or the routine or unit."""
        return (self.blocks or self.chain)[0]

    def list_scopes(self) -> tuple[Base, ...]:
        """List scopes, innermost first."""
        return self.blocks + self.chain

    def find_meaning(self, name: str) -> Resolution:
        """Find what this name means here."""
        return self.modules.resolver.find_meaning(self.list_scopes(), name)

    def find_constant_value(self, text: str) -> int | None:
        """
        Find the value of an INTEGER constant expression here, None where it
        has none or the sources do not show it.
        """
        try:
            # The evaluator takes a name or digits, as most kinds are, as text.
            expression = (
                text
                if text.isidentifier() or text.isdigit()
                else parse_alone(Expr, text)
            )
        except NoMatchError:
            return None
        return self.modules.constants.find_value(expression, self.list_scopes())

    def find_origins(
        self, name: str, *, type_name: bool = False
    ) -> Origins | None:
        """Find each meaning this name may have here."""
        return self.modules.resolver.find_origins(
            self.list_scopes(), name, type_name=type_name
        )

    def find_exposure(self, name: str) -> str | None:
        """
        Find what exposes a visible variable, such as ASYNCHRONOUS.

        Returns None where the sources show no exposure.
        """
        return self._find_exposure_in(self.list_scopes(), name, set())

    def _find_exposure_in(
        self, scopes: Sequence[Base], name: str, seen: set[tuple[str, str]]
    ) -> str | None:
        """Find what exposes the variable this name denotes here."""
        resolver = self.modules.resolver
        for index, node in enumerate(scopes):
            found = resolver.find_in_scope(node, name)
            if found is not None:
                imported_at = index
                break
        else:
            return None

        # A local declaration hides outer names.
        # An ASYNCHRONOUS statement can also expose an import
        # without declaring it.
        scope = self.modules.read_scope(node)
        if name in scope.exposures:
            return scope.exposures[name]

        if isinstance(found, Declared):
            if found.module is None:
                return None

            return self.modules.find_import_exposure(
                scopes, imported_at, found
            ) or self.modules.read_declaring(found).exposures.get(found.name)

        # A separate ASYNCHRONOUS statement may leave resolution undecided.
        # Follow accessible imports of this name even without a declaration.
        for brought in list_brought_from(scope.imports, name):
            original = brought.original_name
            key = brought.module, original
            if key in seen:
                continue

            module = resolver.find_used(brought)
            if module is None or not resolver.is_exported(
                brought.module, original
            ):
                continue

            seen.add(key)
            exposure = self._find_exposure_in((module,), original, seen)
            if exposure is not None:
                return exposure
        return None

    def _find_in_scopes[Offered: (Declaration, DerivedType)](
        self,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        *,
        type_name: bool = False,
    ) -> Meaning[Offered] | Unknown | None:
        """
        Find what the routine means by ``name`` in ``table``.

        The name means what ``resolver.Resolver.find_meaning`` says.
        ``table`` gives the variables or the derived types of a scope, and
        ``type_name`` tells which.
        Returns None where it means no such thing, and UNKNOWN where the
        sources do not show it.
        """
        found = self.modules.resolver.find_meaning(
            self.list_scopes(), name, type_name=type_name
        )
        return (
            self.modules.read_meaning(found, table)
            if isinstance(found, Declared)
            else found
        )

    def _list_type_chain(
        self, module: str | None, type_name: str | None
    ) -> Iterator[Meaning[DerivedType] | Unknown]:
        """
        Yield the declared type followed by each parent, the last one UNKNOWN
        where the sources do not show it.
        """
        seen: set[tuple[str | None, str]] = set()
        lookup: VisibleNames = self
        while type_name is not None and (module, type_name) not in seen:
            seen.add((module, type_name))
            defined = lookup._find_derived_type(module, type_name)
            if not isinstance(defined, Meaning):
                yield UNKNOWN
                return
            yield defined
            module, type_name = defined.module, defined.value.parent
            if type_name and module is None:
                scope = defined.value.scope
                if scope is not None:
                    lookup = lookup.enter(scope)

    def _find_derived_type(
        self, module: str | None, name: str
    ) -> Meaning[DerivedType] | Unknown | None:
        """
        Find the derived type ``name`` and the module that defines it.

        The type is looked for as ``module``, which declares what is of the
        type, sees it or, where ``module`` is None, as the routine and its hosts
        see it.
        """
        if module is not None:
            return self.modules.find_within(
                module, name, lambda offer: offer.types, type_name=True
            )

        return self._find_in_scopes(
            name, lambda offer: offer.types, type_name=True
        )

    def _find_component(
        self, module: str | None, type_name: str | None, name: str
    ) -> Component[Meaning[DerivedType]] | Unknown | None:
        """
        Find the type that declares the component ``name``.

        The type is ``type_name`` as ``module`` sees it or, where ``module`` is
        None, as the routine sees it.
        A component that the type does not define is looked for in the type it
        extends.
        Returns None for an intrinsic type and where no type declares it, and
        UNKNOWN where the sources do not show a type.
        """
        for owner in self._list_type_chain(module, type_name):
            if isinstance(owner, Unknown):
                return owner
            component = owner.value.find_component(name)
            if isinstance(component, Declaration):
                return Component(component, owner)
        return None

    def select_component(
        self, type_spec: str, name: str
    ) -> Component[VisibleNames] | Unknown | None:
        """
        Read a component and enter the scope that defines its type.

        Returns None where no type declares it, and UNKNOWN where the sources
        do not show a type.
        """
        found = self._find_component(
            None, read_derived_type_name(type_spec), name
        )
        if not isinstance(found, Component):
            return found
        scope = found.owner.value.scope
        if scope is None:
            return UNKNOWN
        return Component(found.declaration, self.enter(scope))

    def find_visible_module_variable(
        self, name: str
    ) -> Entity | Unknown | None:
        """
        Find a visible module variable, including names brought by BLOCKs.

        Returns None for any other name, and UNKNOWN where the sources do not
        tell all of it.
        """
        found = self.modules.resolver.find_visible_declaration(
            self.list_scopes(), name
        )
        if not isinstance(found, Declared):
            return found

        scope = self.modules.read_declaring(found)
        module = found.module or scope.module
        if module is None or scope.names_no_variable(found.name):
            return None
        return (
            UNKNOWN
            if scope.variables.get(found.name) is None
            else Entity(module, found.name)
        )

    def read_scope_name(self, found: Declared) -> str:
        """Read the name of the scope where a name was found."""
        return read_scope_name(
            found, self.modules.resolver, self.chain, self.qualified
        )

    def enter_declaring(self, origin: Declared) -> VisibleNames:
        """Look up names where a declaration gets its meaning."""
        return self.enter(self.modules.resolver.find_declaring_node(origin))

    def enter_declaration(self, origin: Declared) -> VisibleNames:
        """
        Look up names where the declaration of a variable is written.

        That is where it gets its meaning, except in the body of ``module
        procedure run``: an interface declares its dummy arguments and result,
        and the body may give their type names another meaning.
        """
        declaring = self.enter_declaring(origin)
        return declaring.look_at_header(origin.name)

    def look_at_header(self, name: str | None = None) -> VisibleNames:
        """Use a separate interface for its arguments and result only."""
        node = self.innermost
        header = find_header(node)
        # A separate module body shares its header with its interface.
        if header is None or (interface := get_parent(header)) is node:
            return self
        if interface is None or (
            name is not None
            and name not in list_dummy_names(node)
            and (
                kind_of(header) != "Function_Stmt"
                or name != get_result_name(header)
            )
        ):
            return self
        unit = next(filter(is_module, walk_ancestors(interface)))
        host = self.enter(unit)
        return VisibleNames(
            (interface, *host.chain), host.qualified, self.modules
        )

    def enter(self, node: Base) -> VisibleNames:
        """Look up names from an enclosing scope or a module."""
        for place, block in enumerate(self.blocks):
            if block is node:
                return VisibleNames(
                    self.chain,
                    self.qualified,
                    self.modules,
                    self.blocks[place:],
                )
        for place, scope in enumerate(self.chain):
            if scope is node:
                return VisibleNames(
                    self.chain[place:],
                    read_chain_scope_name(self.chain, self.qualified, place),
                    self.modules,
                )
        return VisibleNames((node,), get_module_name(node), self.modules)


class Names(VisibleNames):
    """
    What the scopes of one routine declare, and what reaches them from
    modules.

    A name means what ``resolver.Resolver.find_meaning`` says in the routine.
    """

    dummies: set[str]

    def __init__(self, scope: Routine, modules: Modules):
        super().__init__(scope.chain, scope.qualified, modules)
        self.resolver = modules.resolver
        self.scopes = [modules.read_scope(node) for node in self.chain]

        self.own = self.scopes[0].declarations
        self.scope = scope
        self.dummies = set(list_dummy_names(scope.node))
        self.node = scope.node

    @property
    def own_scope(self) -> _Scope:
        """What the routine itself declares and brings."""
        return self.scopes[0]

    def look_at(self, at: Base) -> VisibleNames:
        """
        Look up names as a node of the routine sees them: from the constructs
        around it out to the routine and its hosts.
        """
        constructs = tuple(list_constructs_at(at))
        return (
            VisibleNames(self.chain, self.qualified, self.modules, constructs)
            if constructs
            else self
        )

    def find_host_declaration(
        self, name: str, statement: Base
    ) -> Declaration | Unknown | None:
        """
        Read the type declaration in this routine or its hosts at a statement.

        A type spec copied into the routine may rely on names it cannot see
        if a BLOCK or a different module declares the variable.
        Returns None for such a variable and for one without a type
        declaration, and UNKNOWN where the sources do not show what the name
        means.
        """
        found = self.resolver.find_meaning(
            self.scope.list_scopes_at(statement), name
        )
        if not isinstance(found, Declared):
            return found
        if found.node is None or found.is_in_construct():
            return None

        # A header supplies the type to copy, but says nothing about
        # attributes given separately (e.g. POINTER or DIMENSION).
        # Leave the general lookup used for alias checks unchanged.
        header = find_part(found.node, "Function_Stmt")
        if header is not None and get_result_name(header) == found.name:
            spec = find_result_type_spec(header)
            if kind_of(spec) == "Intrinsic_Type_Spec":
                return Declaration(str(spec), "", None, False)

        return self.modules.read_declaring(found).declarations.get(found.name)

    def declares(self, name: str) -> bool:
        """Does this routine declare the variable, including its own result?"""
        if name in self.own:
            return True

        header = find_part(self.node, "Function_Stmt")
        return header is not None and get_result_name(header) == name

    def find(self, name: str) -> Declaration | Unknown | None:
        """
        Find the declaration of ``name`` (see ``locate``).
        """
        found = self.locate(name)
        return found.declaration if isinstance(found, Located) else found

    def locate(self, name: str) -> Located | Unknown | None:
        """
        Find the declaration of ``name`` and the module that declares it.

        Returns None where the name means no variable that a scope declares,
        and UNKNOWN where the sources do not show what it means or its type
        declaration does not tell all of it (see ``Modules.read_meaning``).
        """
        found = self._find_in_scopes(
            name.lower(), lambda offer: offer.variables
        )
        return (
            Located(found.module, found.value)
            if isinstance(found, Meaning)
            else found
        )

    def find_changed_kind(
        self, spec: Base, module: str | None, *, variable: str | None = None
    ) -> str | None:
        """
        Find the first kind name a copy of a type spec may read differently.

        Compare the routine with the declaring module. For a variable of
        the routine or a host, start at the scope that declares it.
        """
        selector = find_kind_selector(spec)
        if selector is None:
            return None

        origin = self.chain
        if module is not None:
            node = self.modules.find_module(module)
            origin = () if node is None else (node,)
        elif variable is not None:
            declared = self.find_meaning(variable)
            if isinstance(declared, Declared):
                origin = tuple(
                    dropwhile(
                        lambda node: node is not declared.node, self.chain
                    )
                )

        for name in list_kind_names(selector):
            here = self._find_kind(name, self.chain)
            if here is None or here != self._find_kind(name, origin):
                return name
        return None

    def _find_kind(
        self, name: str, chain: Sequence[Base]
    ) -> Variable | int | None:
        """
        Find a named constant by identity, or an intrinsic module kind by
        value.
        An enumerator or an unknown import gives no proof.
        """
        found = self.modules.constants.find_meaning(name, chain)
        if not isinstance(found, Declared):
            return None if isinstance(found, Unknown) else found

        scope = self.modules.read_declaring(found)
        declaration = scope.variables.get(found.name)
        if declaration is None or "parameter" not in declaration.attributes:
            return None
        return Variable(self.read_scope_name(found), found.name)

    def find_module_variable(self, name: str) -> Entity | Unknown | None:
        """
        Find the variable of a module that ``name`` means: the module that
        holds it and the name it has there.

        After ``use fields, only: u => velocity``, ``u`` means
        ``Entity("fields", "velocity")``.
        A variable of the module that the routine is written in goes by its
        own name.
        Returns None for a variable of the routine or of a host routine and for
        a name of no variable, and UNKNOWN where the sources do not tell all of
        it (see ``locate``).
        """
        name = name.lower()
        declaration = self.find(name)
        if not isinstance(declaration, Declaration):
            return declaration

        found = self.find_meaning(name)
        if not isinstance(found, Declared):
            return found

        # The scope that declares the variable: a module, or a routine.
        module = found.module or self.modules.read_declaring(found).module
        return None if module is None else Entity(module, found.name)

    def find_name_of(self, variable: Entity) -> str | None:
        """
        Find a name that the routine sees a variable of a module by: the first
        that ``list_names_of`` lists.

        Returns None where the routine sees the variable by no name.
        """
        return next(self.list_names_of(variable), None)

    def list_names_of(self, variable: Entity) -> Iterator[str]:
        """
        List the names that the routine sees a variable of a module by (see
        ``find_module_variable``).

        The variable's own name comes first, then the names that USE statements
        give.
        """
        names = dict.fromkeys(
            [
                variable.name,
                *(
                    local
                    for scope in self.scopes
                    for local in list_listed_names(scope.imports)
                ),
            ]
        )
        return (
            name
            for name in names
            if self.find_module_variable(name) == variable
        )

    def list_namelist_objects(
        self, group: str, block: Base | None = None
    ) -> frozenset[str] | None:
        """
        List the names by which the routine sees the objects of the namelist
        group ``group``: ``k`` after ``namelist /grp/ k``.

        The group is what ``block``, a BLOCK construct of the routine, makes
        ``group``, or, where it is None, what the routine's scopes make it.
        A group of the routine, of a host or of the module the routine is
        written in gives the names that its scope gives the objects: where the
        routine declares one anew, it sees another variable by that name.
        A group that a USE statement brings gives the names by which the
        routine sees the module's variables (see ``list_names_of``).
        Returns an empty set where ``group`` is no namelist group, and None
        where the sources do not show what ``group`` means or what its
        objects are.
        """
        found = (
            self.find_meaning(group)
            if block is None
            else self.resolver.find_in_scope(block, group)
        )
        if not isinstance(found, Declared):
            return None

        objects = self.resolver.list_namelist_objects(found)
        if objects is None:
            return frozenset()
        if found.module is None:
            return objects

        names: set[str] = set()
        for name in objects:
            variable = self.modules.find_variable_within(found.module, name)
            if not isinstance(variable, Entity):
                return None

            names.update(self.list_names_of(variable))
        return frozenset(names)

    def list_namelist_variables(
        self, group: str, block: Base | None = None
    ) -> frozenset[Variable | Unknown | None]:
        """
        List the variables of the objects of the namelist group ``group``,
        found as ``list_namelist_objects`` finds the group.

        Unlike the names that the routine sees them by, they include an object
        that the routine sees by no name, such as one that a USE statement of
        another module renames.
        An object is UNKNOWN where the sources do not show what its name means
        in the group's scope, and where the routine sees another variable by
        that name.
        """
        found = (
            self.find_meaning(group)
            if block is None
            else self.resolver.find_in_scope(block, group)
        )
        if not isinstance(found, Declared):
            return frozenset({UNKNOWN})

        objects = self.resolver.list_namelist_objects(found) or frozenset()
        if found.module is None:
            return frozenset(
                self._find_variable_named_in(found.node, name)
                for name in objects
            )

        # The module that declares the group names its objects.
        variables: set[Variable | Unknown] = set()
        for name in objects:
            meant = self.resolver.find_within(found.module, name)
            variables.add(
                Variable(meant.module, meant.name)
                if isinstance(meant, Declared) and meant.module is not None
                else UNKNOWN
            )
        return frozenset(variables)

    def _find_variable_named_in(
        self, node: Base | None, name: str
    ) -> Variable | Unknown | None:
        """
        Find the variable that ``name`` means in ``node``, a scope of the
        routine's chain (see ``find_variable``).

        Returns UNKNOWN where the routine sees another variable by that name,
        and where ``node`` is no scope of the chain.
        """
        place = next(
            (place for place, scope in enumerate(self.chain) if scope is node),
            None,
        )
        if place is None:
            return UNKNOWN

        there = self.resolver.find_meaning(self.chain[place:], name)
        here = self.find_meaning(name)
        if not (
            isinstance(there, Declared)
            and isinstance(here, Declared)
            and (there.module, there.name) == (here.module, here.name)
            and there.node is here.node
        ):
            return UNKNOWN
        return self.find_variable(name)

    def find_named(self, name: str) -> Named | None:
        """
        Find what the innermost scope that names ``name`` makes it.

        The scope is the one that ``resolver.Resolver.find_meaning`` finds.
        Where the sources do not show what the name means, it is no known
        array.
        Returns None where no scope names the name.
        """
        return self._read_named(self.find_meaning(name))

    def find_named_in(self, block: Base, name: str) -> Named | None:
        """
        Find what a BLOCK construct makes ``name``, as ``find_named`` finds it
        in a scope of the routine; None where the construct does not name it.
        """
        return self._read_named(self.resolver.find_in_scope(block, name))

    def _read_named(self, found: Resolution) -> Named | None:
        """
        Read what a scope makes the name that the resolver found it names: its
        type declaration, whether it is an array, and its aliasing attributes.

        Returns None where the resolver found no scope.
        """
        if found is None:
            return None
        if found is UNKNOWN:
            return Named(None, is_array=False)

        scope = self.modules.read_declaring(found)
        declared = scope.variables.get(found.name)
        return Named(
            None if declared is None else Located(found.module, declared),
            found.name in scope.arrays,
            scope.type_specs.get(found.name),
            attributes_known=found.name not in scope.not_variables,
            is_pointer=found.name in scope.pointers,
            is_target=found.name in scope.targets,
        )

    def find_variable(self, name: str) -> Variable | Unknown | None:
        """
        Find the ``Variable`` that the lower-case ``name`` stands for in the
        routine, as ``resolver.Resolver.find_meaning`` finds it.

        Returns UNKNOWN where the sources do not show what the name means, and
        None where no scope names it.
        """
        found = self.find_meaning(name)
        if not isinstance(found, Declared):
            return found
        return Variable(self.read_scope_name(found), found.name)

    def find_entity(self, name: str) -> Entity | Unknown | None:
        """
        Find the ``Entity`` that ``name`` stands for, as ``locate`` finds it.

        Two names of one variable find the same.
        Returns None where no scope names it, and UNKNOWN where the sources do
        not show what it means.
        """
        found = self.find_meaning(name.lower())
        return (
            Entity(found.module, found.name)
            if isinstance(found, Declared)
            else found
        )

    def find_module_type(self, dummy: str) -> DerivedType | None:
        """Find the type of a dummy if the routine's own module defines it."""
        declared = self.locate(dummy)
        name = (
            read_derived_type_name(declared.declaration.dtype)
            if isinstance(declared, Located)
            else None
        )
        if name is None or self.scopes[-1].module is None:
            return None

        # A USE in the routine may hide a type of the module's.
        found = self._find_derived_type(None, name)
        return (
            found.value
            if isinstance(found, Meaning)
            and found.value is self.scopes[-1].types.get(name)
            else None
        )

    def find_component(
        self, path: Sequence[str]
    ) -> Declaration | Unknown | None:
        """
        Find the declaration of what a path of names selects, that of ``coef``
        for ``("last", "coef")`` (see ``locate_component``).
        """
        found = self.locate_component(path)
        return found.declaration if isinstance(found, Located) else found

    def locate_component(self, path: Sequence[str]) -> Located | Unknown | None:
        """
        Locate what a path of names selects, as ``locate`` does.

        The path selects a variable, ``("a",)`` for ``a``, or a component of
        one, ``("object", "a")`` for ``object%a``. A component is declared where
        its type, or a type that it extends, is defined.
        Returns None where no scope declares the variable or no type the
        component, and UNKNOWN where the sources do not show it.
        """
        return self._locate_components(self.locate(path[0]), path[1:])

    def find_component_of(
        self, found: Named, components: Sequence[str]
    ) -> Named | Unknown | None:
        """
        Find what a path of components selects of what ``found`` names: ``x``
        for what names ``one`` and ``["x"]`` in ``one%x``.

        The components are those of the type that the name's declaration gives,
        as the scope that declares it sees the type (see ``locate_component``).
        No components select what ``found`` names itself.
        Returns None where no type declares the component, and UNKNOWN where
        the sources do not show a type on the way.
        """
        if not components:
            return found

        located = self._locate_components(
            UNKNOWN if found.located is None else found.located, components
        )
        if not isinstance(located, Located):
            return located

        declared = located.declaration
        return Named(
            located,
            declared.bounds is not None,
            declared.dtype,
            attributes_known=True,
            is_pointer="pointer" in declared.attributes,
            is_target="target" in declared.attributes,
        )

    def may_be_pointer(self, found: Named, components: Sequence[str]) -> bool:
        """
        Tell whether what a path of components selects of what ``found`` names
        may be a pointer.

        It may where its declaration has the POINTER attribute, or where none
        tells what it is.
        A parent component is part of the object, never a pointer.
        """
        if not components:
            return not found.attributes_known or found.is_pointer

        located = self._locate_components(found.located, components)
        return (
            not isinstance(located, Located)
            or "pointer" in located.declaration.attributes
        )

    def may_be_target(self, found: Named, components: Sequence[str]) -> bool:
        """
        Tell whether what a path of components selects of what ``found`` names
        may be a target.

        It may where its base or any component along the path has the TARGET
        attribute, or where no declaration tells what it is.
        """
        if not found.attributes_known or found.is_target:
            return True

        for end in range(1, len(components) + 1):
            located = self._locate_components(found.located, components[:end])
            if (
                not isinstance(located, Located)
                or "target" in located.declaration.attributes
            ):
                return True
        return False

    def read_aliasing(self, paths: Iterable[Sequence[str]]) -> Aliasing:
        """
        Tell whether any variable in ``paths`` has the TARGET or POINTER
        attribute.

        Variables with no visible declaration in the resolved scopes are
        ignored rather than treated as aliased.
        """
        has_target = False
        has_pointer = False
        for path in paths:
            found = self.find_named(path[0])
            if found is None:
                continue

            has_target = has_target or found.is_target
            has_pointer = has_pointer or found.is_pointer
            if len(path) > 1 and (
                found.located is not None or found.attributes_known
            ):
                components = path[1:]
                has_target = has_target or self.may_be_target(found, components)
                for end in range(1, len(components) + 1):
                    has_pointer = has_pointer or self.may_be_pointer(
                        found, components[:end]
                    )
        return Aliasing(has_target, has_pointer)

    def may_hold_pointer(self, found: Named, components: Sequence[str]) -> bool:
        """
        Tell whether what a path of components selects of what ``found`` names
        may hold a pointer.

        It may where it is no variable of an intrinsic type: an object of a
        derived type may have pointers among its components, and of a variable
        without a type declaration nothing is told.
        The path is that of ``find_component_of``.
        """
        selected = self.find_component_of(found, components)
        return (
            not isinstance(selected, Named)
            or selected.type_spec is None
            or not _INTRINSIC_TYPE.match(normalize(selected.type_spec))
        )

    def _locate_components(
        self, found: Located | Unknown | None, components: Sequence[str]
    ) -> Located | Unknown | None:
        """
        Locate what a path of components selects of the variable that
        ``found`` locates, as ``locate_component`` does.
        """
        for name in components:
            if not isinstance(found, Located):
                return found

            selected = self._find_component(
                found.module,
                read_derived_type_name(found.declaration.dtype),
                name,
            )
            if not isinstance(selected, Component):
                return selected
            found = Located(selected.owner.module, selected.declaration)
        return found

    def drop_parent_components(self, path: Sequence[str]) -> tuple[str, ...]:
        """
        Leave the parent components out of a path that ``locate_component``
        takes.

        ``d%base%u`` and ``d%u`` name one component where the type of ``d``
        extends ``base``: both paths give ``("d", "u")``.
        """
        kept = [path[0]]
        for end, name in enumerate(path[1:], 1):
            holder = self.locate_component(path[:end])
            selected = (
                self._find_component(
                    holder.module,
                    read_derived_type_name(holder.declaration.dtype),
                    name,
                )
                if isinstance(holder, Located)
                else holder
            )
            if (
                not isinstance(selected, Component)
                or selected.owner.value.parent != name
            ):
                kept.append(name)
        return tuple(kept)

    def identify(self, path: Sequence[str]) -> tuple[Hashable, ...]:
        """
        Identify what a path that ``locate_component`` takes selects.

        All paths to it give the same: two names can mean one variable, after
        USE statements that rename it, and parent components can be left out.
        """
        holder, *selected = self.drop_parent_components(path)
        variable = self.find_variable(holder)
        return (
            variable if isinstance(variable, Variable) else holder,
            *selected,
        )

    def has_trivial_finalization(self, declared: Declaration) -> bool:
        """
        Prove that finalizing a local of derived type runs no routine.

        Require a fixed type with only intrinsic components. A parent or a
        component can be of a type that the sources do not hold, and so can an
        extension that a CLASS object has.
        """
        if normalize(declared.dtype).startswith("class("):
            return False
        name = read_derived_type_name(declared.dtype)
        if name is None:
            return False

        found = self._find_derived_type(None, name)
        if not isinstance(found, Meaning):
            return is_interoperable_pointer(self.find_origins(name))

        return found.value.parent is None and all(
            _INTRINSIC_TYPE.match(normalize(component.dtype))
            for component in found.value.components.values()
        )

    def has_fixed_binding(self, receiver: Located, name: str) -> bool:
        """
        Tell whether the declared type fixes which binding a call runs.

        An extension supplied by the caller may override a CLASS object's
        binding, even when every implementation in the sources is safe.
        """
        polymorphic = normalize(receiver.declaration.dtype).startswith("class(")
        for owner in self._list_type_chain(
            receiver.module, read_derived_type_name(receiver.declaration.dtype)
        ):
            if isinstance(owner, Unknown):
                return False
            for binding in walk(owner.value.definition):
                if kind_of(binding) == "Specific_Binding":
                    specific = read_specific_binding(binding)
                    if specific.name == name:
                        return "deferred" not in specific.attributes and (
                            not polymorphic
                            or "non_overridable" in specific.attributes
                        )
                elif kind_of(binding) == "Generic_Binding":
                    if read_generic_binding(binding).spec.lower() == name:
                        return not polymorphic
        return False

    def is_array(self, name: str) -> bool:
        """
        Tell whether ``name`` is an array that its type declaration shapes, or
        a DIMENSION statement alone.

        A name that another statement shapes, such as ``w`` after
        ``target :: w(8)``, is none here: nothing is told of it (see
        ``_Scope``).
        ``find_named`` tells it for an array.
        """
        found = self.find(name)
        return isinstance(found, Declaration) and found.bounds is not None

    def read_rank(self, name: str) -> int:
        """
        Read the rank of ``name``, 0 for a scalar.

        Raises ``Unchanged`` when the sources do not say, and for an array that
        is a pointer or has no declared extent.
        """
        name = name.lower()
        found = self.find(name)
        if not isinstance(found, Declaration):
            raise Unchanged(
                f"{name} is not declared in the project's sources with all its attributes"
            )

        if found.bounds is None:
            return 0

        if "pointer" in found.attributes:
            raise Unchanged(
                f"{name} is a pointer and may share storage with another array"
            )

        axes = found.axes
        if axes and axes[-1].upper.strip() == "*":
            raise Unchanged(f"{name} has no declared extent")

        if axes is None:
            raise Unchanged(f"{name} has assumed rank")
        return len(axes)

    def is_allocatable(self, name: str) -> bool:
        """
        Tell whether ``name`` is allocatable.

        Raises ``Unchanged`` when the sources do not say.
        """
        found = self.find(name)
        if not isinstance(found, Declaration):
            raise Unchanged(
                f"{name} is not declared in the project's sources with all its attributes"
            )
        return "allocatable" in found.attributes

    def _find_one_call_variable(self, name: str) -> Declaration | None:
        """
        Find the declaration of a variable of the routine's own that lives for
        one call.

        Returns None for any other name, and for one that a statement besides
        its type declaration and a DIMENSION statement names: one that gives it
        storage, a value or an attribute, such as SAVE, DATA or TARGET (see
        ``_Scope``).
        """
        found = self.scopes[0].find_one_call_local(name)
        if (
            found is None
            or name in self.dummies
            or _LASTING.search(found.attributes)
        ):
            return None
        return found

    def keeps_value(self, declared: Declaration) -> bool:
        """Tell whether this routine keeps a variable between calls."""
        return self.scopes[0].keeps_value(declared)

    def is_private(self, name: str) -> bool:
        """
        Check whether ``name`` is an array of the routine's own, with no life
        beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        return self._find_one_call_variable(name.lower()) is not None

    def find_reach(self, name: str) -> Reach:
        """
        Find what besides the routine's own statements may change the
        lower-case ``name`` while the routine runs (see ``Reach``).
        """
        found = self.find_named(name)
        declared = (
            found.located.declaration
            if found is not None and found.located is not None
            else None
        )

        # A variable that a statement besides its type declaration stores, by
        # EQUIVALENCE or as a TARGET or a POINTER, has none here.
        if declared is None or _POINTED.search(declared.attributes):
            return Reach.ANYTHING
        if "parameter" in declared.attributes:
            return Reach.NOTHING

        # A saved variable keeps its value from one call to the next.
        saved = name not in self.dummies and self.keeps_value(declared)
        if name in self.own and not saved and name not in self.named_inside:
            return Reach.NOTHING
        return Reach.CALLS

    @cached_property
    def named_inside(self) -> set[str]:
        """
        The names that the routine's internal routines name without declaring
        them: those of the routine, or of its hosts, that they may change.

        A namelist group of the routine that they name brings the group's
        objects: ``read (buf, nml=grp)`` changes them.
        A name that an internal routine gives a meaning of its own, such as a
        group of its own, is none of these (see ``resolver.ScopeNames``).
        """
        found: set[str] = set()
        for inner in list_written_in(self.node):
            own = {
                *read_declarations(inner),
                *collect_escaping_names(inner),
                *read_scope_names(inner).named,
            }
            found |= set(list_names_in(inner)) - own

        groups = read_scope_names(self.node).namelists
        return found.union(*(groups[name] for name in found & groups.keys()))

    def is_own_scalar(self, name: str) -> bool:
        """
        Check whether the lower-case ``name`` is a scalar of the routine's own,
        with no life beyond one call.
        """
        found = self._find_one_call_variable(name)
        return found is not None and found.bounds is None
