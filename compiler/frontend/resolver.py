"""
What a name means in a scope of the sources: which scope gives it its meaning,
and the name it has there.

The frontend, the passes on the source text and the reader of **Named
constants** all ask this one resolver (see ``Resolver``).
A name means what the innermost scope that names it says.
A scope names what it gives a meaning of its own (see ``ScopeNames``), what
its USE statements bring, and, where it has an INCLUDE line, any name.
In::

    module grid
      real :: dx(10)
    contains
      subroutine step()
        use sizes, only: dx
        dx = 1
      end subroutine
    end module

``dx`` in ``step`` is the variable ``dx`` of ``sizes``, not the array of
``grid``.
The resolver assumes one source per module: a preparation refuses a project
whose sources hold one module twice.
"""

from __future__ import annotations

import re
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import copy
from enum import Enum
from fnmatch import fnmatchcase
from functools import lru_cache
from string import ascii_lowercase
from typing import NamedTuple, Protocol

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ARRAY_ATTRIBUTES,
    ASSOCIATION_HEADERS,
    find_header,
    find_part,
    get_access_spec,
    get_array_specs,
    get_association_header,
    get_entry_name,
    get_generic_name,
    get_module_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_access_names,
    list_associations,
    list_attributes,
    list_children,
    list_constant_names,
    list_data_objects,
    list_declared_names,
    list_dummy_argument_names,
    list_entity_names,
    list_enumerators,
    list_equivalence_objects,
    list_namelist_groups,
    list_written_in,
    parse_fortran,
    read_implicit_types,
    require_part,
    walk_ancestors,
)
from compiler.frontend.uses import (
    OPENMP_MODULE,
    OPENMP_PREFIXES,
    UseItem,
    is_intrinsic_module,
    may_bring_intrinsic_name,
    may_mean_source,
    read_use_statement,
)

# The line that opens a module, with the module's name.
_MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")

# The most nodes whose readings a ``NodeCache`` keeps.
# A routine and its hosts are asked about many times in a row.
_KEPT_NODES = 64

# The statements that give each name of their list an attribute, and nothing
# else: ``save :: k`` names ``k``.
_LISTING = frozenset(
    {
        "Bind_Stmt",
        "Contiguous_Stmt",
        "Intent_Stmt",
        "Optional_Stmt",
        "Protected_Stmt",
        "Save_Stmt",
        "Value_Stmt",
    }
)

# The statement that may give an entity of an outer scope an attribute in this
# one (Fortran 2018, 8.5.4): a name that only it mentions means what the
# sources do not show.
_UNDECIDING = frozenset({"Asynchronous_Stmt"})

# The statements whose names are no variables.
_NO_VARIABLES = frozenset(
    {
        "Enum_Def",
        "External_Stmt",
        "Interface_Block",
        "Intrinsic_Stmt",
        "Procedure_Declaration_Stmt",
    }
)

# Statements that give names more than a type, shape and contiguity.
_ATTRIBUTING = frozenset(
    {
        "Data_Stmt",
        "Equivalence_Stmt",
        "Parameter_Stmt",
        *(_LISTING - {"Contiguous_Stmt"}),
        *(ARRAY_ATTRIBUTES - {"Dimension_Stmt"}),
    }
)


@lru_cache(maxsize=1024)
def _list_held_modules(text: str) -> tuple[str, ...]:
    """
    List the lower-case names of the modules that a source opens, in order.

    ``("kinds", "flow")`` for a source that holds ``module kinds`` and then
    ``module flow``. Each resolver of a preparation asks it for all sources.
    """
    return tuple(name.lower() for name in _MODULE_LINE.findall(text))


def map_held_modules[Source](
    texts: Mapping[Source, str],
) -> dict[str, list[Source]]:
    """
    Map each module that ``texts`` hold to the sources that hold it, in order:
    more than one where sources hold the module twice.
    """
    holding: dict[str, list[Source]] = {}
    for source, text in texts.items():
        for module in _list_held_modules(text):
            holding.setdefault(module, []).append(source)
    return holding


class Import(NamedTuple):
    """
    A USE statement: its module, whether it has ONLY, the names it brings, each
    with its name there, and the module's nature.

    For ``use fields, only: u => velocity, p``: ``fields``, True,
    ``{"u": "velocity", "p": "p"}`` and ``""``.
    """

    module: str
    only: bool
    names: dict[str, str]

    # ``intrinsic`` or ``non_intrinsic`` where the statement says which module
    # it means, else empty (see ``uses.is_intrinsic_module``).
    nature: str

    # The operators and the assignment that it lists, which are no names of
    # variables, by their generic specs: ``operator(+)``.
    operations: tuple[UseItem, ...] = ()

    def list_items(self, name: str) -> Iterator[UseItem]:
        """List what it lists of the kind of ``name``: names or operations."""
        if is_operation(name):
            yield from self.operations
        else:
            for local, remote in self.names.items():
                yield UseItem(local, remote, renamed=local != remote)


def is_operation(name: str) -> bool:
    """Tell a generic spec such as ``operator(+)`` from a name."""
    return "(" in name


def read_imports(node: Base) -> list[Import]:
    """Read the USE statements of a scope."""
    found: list[Import] = []
    for statement in list_children(find_part(node, "Specification_Part")):
        if kind_of(statement) != "Use_Stmt":
            continue

        use = read_use_statement(statement)

        names: dict[str, str] = {}
        for item in use.items:
            if not (
                re.fullmatch(r"\w+", item.local)
                and re.fullmatch(r"\w+", item.remote)
            ):
                continue

            # Keep each meaning of an ambiguous local name as a listed
            # import, just as if it came from a separate ONLY list.
            if item.local in names and names[item.local] != item.remote:
                found.append(
                    Import(
                        use.module, True, {item.local: item.remote}, use.nature
                    )
                )
            else:
                names[item.local] = item.remote

        operations = tuple(
            item for item in use.items if is_operation(item.local)
        )
        found.append(
            Import(use.module, use.only, names, use.nature, operations)
        )
    return found


def list_whole_uses(imports: Iterable[Import]) -> list[str]:
    """
    List the modules that USE statements use without ONLY: ``["grid"]`` for
    ``use grid`` and ``use flow, only: scale``.
    """
    return [statement.module for statement in imports if not statement.only]


def list_listed_names(imports: Iterable[Import]) -> list[str]:
    """
    List the names that USE statements list, by the names that they give:
    ``["s"]`` for ``use flow, only: s => scale``.
    """
    return [local for statement in imports for local in statement.names]


class Brought(NamedTuple):
    """
    A module that a USE statement may bring a name from, and the name that the
    module gives it.
    """

    module: str
    original_name: str

    # Whether the statement lists the name: in its ONLY list, or renamed.
    listed: bool

    # The nature that the statement gives the module (see ``Import``).
    nature: str


def list_brought_from(
    imports: Iterable[Import], name: str
) -> Iterator[Brought]:
    """
    List the modules that USE statements may bring a name from.

    After ``use grid`` and ``use fields, only: u => velocity``, the name ``u``
    may come from ``Brought("grid", "u", listed=False, nature="")`` and
    ``Brought("fields", "velocity", listed=True, nature="")``.
    A statement without ONLY brings no name of its module that a statement of
    the same module renames (Fortran 2018, 14.2.2): after
    ``use grid, only: h => dx`` and ``use grid``, ``dx`` comes from no module.
    """
    imports = list(imports)
    renamed = {
        (statement.module, item.remote)
        for statement in imports
        for item in statement.list_items(name)
        if item.local != item.remote
    }
    for statement in imports:
        module, nature = statement.module, statement.nature
        listed = [
            item for item in statement.list_items(name) if item.local == name
        ]
        for item in listed:
            yield Brought(module, item.remote, listed=True, nature=nature)
        if not listed and not statement.only and (module, name) not in renamed:
            yield Brought(module, name, listed=False, nature=nature)


class Access(NamedTuple):
    """
    What a module lets the scopes that use it see: whether a name is public
    where nothing names it, and, by name, whether one is.
    """

    public: bool
    named: dict[str, bool]

    def shows(self, name: str) -> bool:
        """Tell whether the module lets the scopes that use it see ``name``."""
        return self.named.get(name, self.public)


def read_access(node: Base) -> Access:
    """
    Read which names a module lets the scopes that use it see.

    A PUBLIC or PRIVATE statement without names sets the default.
    One with names, and a PUBLIC or PRIVATE attribute, set it for those names.
    In a module that declares::

        private
        public :: step
        real, public :: dt
        real :: dx

    the scopes that use it see ``step`` and ``dt``, but not ``dx``.
    """
    public = True
    named: dict[str, bool] = {}
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Access_Stmt":
            is_public = get_access_spec(statement) == "public"
            listed = list_access_names(statement)
            if listed is None:
                public = is_public
            else:
                named |= dict.fromkeys(listed, is_public)
            continue

        if kind in {"Type_Declaration_Stmt", "Procedure_Declaration_Stmt"}:
            declaring_statement = statement
        elif kind == "Derived_Type_Def":
            declaring_statement = require_part(statement, "Derived_Type_Stmt")
        else:
            continue

        attributes = list_attributes(declaring_statement)
        declared = list_declared_names(declaring_statement)
        for attribute in attributes:
            if attribute.upper() in {"PUBLIC", "PRIVATE"}:
                named |= dict.fromkeys(declared, attribute.upper() == "PUBLIC")
    return Access(public=public, named=named)


def _includes_file(node: Base) -> bool:
    """
    Tell whether a scope has an INCLUDE line of its own.

    In its specification part, the file may declare any name, give any
    attribute and, in a module, make any name public or private.
    After its CONTAINS, the file may write a routine of any name.
    """
    written = (
        item
        for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part")
        for item in list_children(find_part(node, part))
    )
    return any(
        kind_of(item) == "Include_Stmt"
        for item in (*walk(find_part(node, "Specification_Part")), *written)
    )


def _read_first_name(node: Base) -> str:
    """
    Read the lower-case name that an object of a DATA or EQUIVALENCE statement
    begins with: ``b`` for ``b(i)`` and for ``b%c``.
    """
    return next(
        str(item).lower() for item in walk(node) if kind_of(item) == "Name"
    )


def _list_named_by(statement: Base) -> Iterator[str]:
    """
    List the lower-case names that a statement of a specification part names:
    those it declares, or gives an attribute, a value or storage.

    It leaves out the names that it only reads, such as ``n`` in
    ``dimension a(n)`` or in ``parameter (m = n + 1)``.
    """
    kind = kind_of(statement)
    if kind in {
        "Type_Declaration_Stmt",
        "Procedure_Declaration_Stmt",
        "External_Stmt",
        "Intrinsic_Stmt",
    }:
        yield from list_declared_names(statement)
    elif kind == "Derived_Type_Def":
        yield from list_declared_names(
            require_part(statement, "Derived_Type_Stmt")
        )
    elif kind == "Interface_Block":
        yield from _list_interface_names(statement)
    elif kind == "Parameter_Stmt":
        yield from list_constant_names(statement)
    elif kind in _LISTING | _UNDECIDING:
        yield from list_entity_names(statement)
    elif kind == "Data_Stmt":
        yield from map(_read_first_name, list_data_objects(statement))
    elif kind == "Enum_Def":
        yield from list_enumerators(statement)
    elif kind in ARRAY_ATTRIBUTES:
        yield from get_array_specs(statement)
    elif kind == "Equivalence_Stmt":
        yield from map(_read_first_name, list_equivalence_objects(statement))


def _list_interface_names(block: Base) -> Iterator[str]:
    """
    List the lower-case names that an interface block gives: its generic
    name and the names of its interface bodies.
    """
    generic = get_generic_name(block, operations=True)
    if generic is not None:
        yield generic

    for body in block.content:
        header = find_header(body)
        if header is not None:
            yield get_routine_name(header)


def _list_header_names(node: Base) -> Iterator[str]:
    """
    List the lower-case names that a routine's **Header** gives: its **Dummy
    arguments** and, for a function, its result.
    """
    header = find_header(node)
    if header is None:
        return

    yield from list_dummy_argument_names(header)
    if kind_of(header) == "Function_Stmt":
        yield get_result_name(header)


def list_scope_statements(
    scope: Base, *, specification_only: bool = False
) -> Iterator[Base]:
    """
    List the statements of a scope itself, without those inside constructs.

    The parser takes a statement function for the first executable statement.
    Declarations after it stand in another ``Specification_Part``, which
    passes that read only the first do not see.
    """
    for part in list_children(scope):
        if kind_of(part) != "Specification_Part" and (
            specification_only or kind_of(part) != "Execution_Part"
        ):
            continue

        for statement in list_children(part):
            # PARAMETER statements can stand among IMPLICIT ones.
            if kind_of(statement) == "Implicit_Part":
                yield from list_children(statement)
            else:
                yield statement


def list_specification_statements(node: Base) -> Iterator[Base]:
    """List statements in every specification part of this scope."""
    return list_scope_statements(node, specification_only=True)


class ImplicitType(NamedTuple):
    """The type of undeclared names and where its kind names are resolved."""

    spec: str | Base
    scope: Base | None = None

    @property
    def dtype(self) -> str:
        """Read the Type spec as written, or the default REAL or INTEGER."""
        return str(self.spec)


# The types that names have by their first letter without IMPLICIT statements.
_DEFAULT_IMPLICIT_TYPES = {
    letter: ImplicitType("INTEGER" if letter in "ijklmn" else "REAL")
    for letter in ascii_lowercase
}


def list_typing_scopes(scope: Base) -> list[Base]:
    """
    List the scopes whose IMPLICIT statements hold in a scope: itself and its
    hosts, from the inside out.

    An interface body takes nothing from its host.
    """
    found: list[Base] = []
    for node in (scope, *walk_ancestors(scope)):
        found.append(node)
        if kind_of(node) in {"Subroutine_Body", "Function_Body"}:
            break
    return found


def find_implicit_types(scope: Base) -> dict[str, ImplicitType]:
    """
    Find the type that a scope gives names without a type declaration, by
    their first letter.
    """
    types = dict(_DEFAULT_IMPLICIT_TYPES)
    for host in reversed(list_typing_scopes(scope)):
        for statement in list_scope_statements(host):
            if kind_of(statement) != "Implicit_Stmt":
                continue

            given = read_implicit_types(statement)
            if given is None:
                types.clear()
            else:
                for letter, dtype in given.items():
                    types[letter] = ImplicitType(dtype, host)
    return types


class ScopeNames(NamedTuple):
    """
    What a module, a routine, a main program, a BLOCK construct or a
    construct with associate names names itself: the names it gives a meaning
    of its own, which hides what an outer scope means by them.

    Also the USE statements that may bring it other names, and its INCLUDE
    line, whose file may bring any name.
    """

    # What its specification part declares, gives an attribute, a value or
    # storage (type declarations, attribute statements, PARAMETER, SAVE, DATA,
    # NAMELIST groups and objects, enumerators, interfaces, PROCEDURE
    # declarations, EXTERNAL and INTRINSIC statements, derived types), the names
    # of its **Header**, the routines it writes, and their ENTRY names.
    # A PUBLIC or PRIVATE statement names nothing: its names may be brought.
    named: frozenset[str]

    # Those of ``named`` that it gives a meaning that is no variable: the
    # routines it writes or names, their ENTRY names, namelist groups and
    # enumerators.
    not_variables: frozenset[str]

    # The names and generic specs that its generic interfaces give, such as
    # ``step`` and ``operator(+)``.
    generics: frozenset[str]

    # The derived types that it defines.
    types: frozenset[str]

    # Those of ``named`` that a statement other than a type declaration or a
    # DIMENSION or CONTIGUOUS statement gives an attribute, a value or
    # storage, such as ``k`` after ``save :: k`` or ``data k /1/``.
    attributed: frozenset[str]

    # The names that only ASYNCHRONOUS statements mention: they
    # may be those of an outer scope or the scope's own, so what they mean the
    # sources do not show.
    undecided: frozenset[str]

    # The objects of its NAMELIST groups that it names in no other way.
    # Each means what a reference to it means: what a USE statement brings,
    # else what an outer scope means by it, and where none names it, an
    # implicit variable of this scope.
    listed: frozenset[str]

    # The objects of each namelist group that it declares, by the group's name:
    # ``{"settings": {"k", "x"}}`` for ``namelist /settings/ k, x``.
    # A group that several NAMELIST statements name has the objects of each.
    namelists: Mapping[str, frozenset[str]]

    imports: list[Import]

    # Whether it has an INCLUDE line of its own (see ``_includes_file``).
    includes: bool

    def mentions(self, name: str) -> bool:
        """
        Tell whether the scope mentions ``name`` itself: names it, leaves its
        meaning undecided, or lists it in a namelist group.
        """
        return (
            name in self.named or name in self.undecided or name in self.listed
        )


# The constructs that give names a meaning of their own, and the statement that
# opens each.
_NAMING_HEADERS = {"Block_Construct": "Block_Stmt", **ASSOCIATION_HEADERS}
NAMING_CONSTRUCTS = frozenset(_NAMING_HEADERS)


def opens_naming_construct(node: Base) -> bool:
    """
    Tell whether a node is the statement that opens a BLOCK, an ASSOCIATE or a
    SELECT TYPE construct. Its selectors see the names around the construct.
    """
    return kind_of(node) in _NAMING_HEADERS.values()


def list_constructs_at(node: Base) -> Iterator[Base]:
    """
    List the BLOCK, ASSOCIATE and SELECT TYPE constructs whose names a node
    sees, innermost first, up to the routine that holds it.

    The selectors of a construct see the names around it.
    """
    below = node
    for outer in walk_ancestors(node):
        kind = kind_of(outer)
        if kind == "Execution_Part":
            return
        if kind in NAMING_CONSTRUCTS and not opens_naming_construct(below):
            yield outer
        below = outer


def _read_associate_names(construct: Base) -> ScopeNames:
    """
    Read the names that an ASSOCIATE or a SELECT TYPE construct gives anew:
    ``p`` and ``w`` for ``associate (p => points(j), w => a(j))``.
    """
    return ScopeNames(
        named=frozenset(
            str(name).lower()
            for name, _ in list_associations(get_association_header(construct))
        ),
        not_variables=frozenset(),
        generics=frozenset(),
        types=frozenset(),
        attributed=frozenset(),
        undecided=frozenset(),
        listed=frozenset(),
        namelists={},
        imports=[],
        includes=False,
    )


def _read_scope_names(node: Base) -> ScopeNames:
    """
    Read what a module, a routine, a main program, a BLOCK construct or a
    construct with associate names names.

    For::

        subroutine step(a)
          real :: a(10)
          integer :: k
          save :: k
          namelist /settings/ k
        contains
          subroutine inner()
          end subroutine
        end subroutine

    it names ``a``, ``k``, ``settings`` and ``inner``, of which ``settings``
    and ``inner`` are no variables, and the SAVE statement gives ``k`` an
    attribute.
    """
    if kind_of(node) in ASSOCIATION_HEADERS:
        return _read_associate_names(node)

    named = set(_list_header_names(node))
    not_variables: set[str] = set()
    generics: set[str] = set()
    attributed: set[str] = set()
    undecided: set[str] = set()
    listed: set[str] = set()
    namelists: dict[str, frozenset[str]] = {}
    for statement in list_specification_statements(node):
        kind = kind_of(statement)
        if kind == "Namelist_Stmt":
            for group in list_namelist_groups(statement):
                objects = frozenset(map(_read_first_name, group.objects))
                not_variables.add(group.name)
                listed |= objects
                namelists[group.name] = (
                    namelists.get(group.name, frozenset()) | objects
                )
            continue

        names = set(_list_named_by(statement))
        if kind in _UNDECIDING:
            undecided |= names
            continue

        named |= names
        if kind in _NO_VARIABLES:
            not_variables |= names
        elif kind in _ATTRIBUTING:
            attributed |= names

        generic = (
            get_generic_name(statement, operations=True)
            if kind == "Interface_Block"
            else None
        )
        if generic is not None:
            generics.add(generic)

    for routine in list_written_in(node):
        header = find_header(routine)
        if header is not None:
            not_variables.add(get_routine_name(header))
        # Accepted code may call a refused routine at an ENTRY statement.
        for statement in list_scope_statements(routine):
            if kind_of(statement) == "Entry_Stmt":
                not_variables.add(get_entry_name(statement))

    named |= not_variables
    return ScopeNames(
        named=frozenset(named),
        not_variables=frozenset(not_variables),
        generics=frozenset(generics),
        types=frozenset(
            name
            for statement in list_specification_statements(node)
            if kind_of(statement) == "Derived_Type_Def"
            for name in _list_named_by(statement)
        ),
        attributed=frozenset(attributed & named),
        undecided=frozenset(undecided - named),
        listed=frozenset(listed - named - undecided),
        namelists=namelists,
        imports=read_imports(node),
        includes=_includes_file(node),
    )


class Declared(NamedTuple):
    """
    The scope that names a name, and the name it has there.

    After ``use sizes, only: p => nx``, ``p`` means
    ``Declared("sizes", "nx")``.
    """

    # The module that names the name.
    # None for a scope that the lookup was asked about.
    module: str | None

    name: str

    # The scope that the lookup was asked about, which names the name.
    # None for a module, which ``Resolver.find_module`` finds.
    node: Base | None = None

    def is_in_construct(self) -> bool:
        """
        Tell whether a BLOCK construct or a construct with associate names
        gives the name its meaning.
        """
        return self.module is None and kind_of(self.node) in NAMING_CONSTRUCTS


class Unknown(Enum):
    """
    The meaning of a name that the sources do not show: an INCLUDE line, or a
    module that no source holds, may give it any.

    A name that two USE statements bring from two entities, and one that a
    USE statement lists where the sources show nothing of that name, have it
    too.
    """

    UNKNOWN = "unknown"


UNKNOWN = Unknown.UNKNOWN


class Origins(NamedTuple):
    """
    Each meaning that a name may have.

    The resolver finds UNKNOWN where modules that no source holds may bring
    the name: these tell what it may be.

    After ``use mpi`` and ``use grid``, where ``grid`` declares ``dx``, ``dx``
    may be ``Declared("grid", "dx")`` or a name of ``mpi``.
    """

    # What the scopes and the modules of the sources may mean by it.
    declared: tuple[Declared, ...] = ()

    # What the intrinsic modules and the modules outside the sources may
    # bring, with the original name before any renames or re-exports.
    intrinsic_names: frozenset[Brought] = frozenset()
    outside_names: frozenset[Brought] = frozenset()

    # Whether an outside module may hide a declaration in an outer scope.
    hidden: bool = False

    # A cycle brings nothing, but a lookup cut short by one is incomplete.
    cyclic: bool = False

    # Two USE lists give the same local name to different module names.
    # Call lookup cannot choose between them by argument types.
    conflicting_lists: bool = False

    @property
    def intrinsic(self) -> frozenset[str]:
        """List the original names in intrinsic modules."""
        return frozenset(item.original_name for item in self.intrinsic_names)

    @property
    def outside(self) -> frozenset[str]:
        """List the modules outside the sources that may bring the name."""
        return frozenset(item.module for item in self.outside_names)

    def is_intrinsic(self) -> bool:
        """Tell whether the name surely is one of an intrinsic module."""
        return bool(self.intrinsic_names) and not (
            self.declared or self.outside_names
        )

    def is_empty(self) -> bool:
        """Tell whether the name may have no meaning here."""
        return not (self.declared or self.intrinsic_names or self.outside_names)

    def join(self, other: Origins) -> Origins:
        """Join the meanings of here and of ``other``."""
        if self is _EMPTY:
            return other
        if other is _EMPTY:
            return self

        # A node of the parser is no key: keep each meaning once by the
        # identity of its scope.
        declared = {
            (found.module, found.name, id(found.node)): found
            for found in (*self.declared, *other.declared)
        }
        return Origins(
            tuple(declared.values()),
            self.intrinsic_names | other.intrinsic_names,
            self.outside_names | other.outside_names,
            self.hidden or other.hidden,
            self.cyclic or other.cyclic,
            self.conflicting_lists or other.conflicting_lists,
        )


_EMPTY = Origins()
_CYCLE = Origins(cyclic=True)

# What a name means: where it is declared, a meaning that the sources do not
# show, or None where no scope names it.
Resolution = Declared | Unknown | None


def _resolve(origins: Origins | None) -> Resolution:
    """Find a single meaning, UNKNOWN if uncertain, None for no match."""
    if origins is None or origins.outside_names or origins.intrinsic_names:
        return UNKNOWN
    if not origins.declared:
        return None
    return origins.declared[0] if len(origins.declared) == 1 else UNKNOWN


class UsedModule(Protocol):
    """
    What a USE statement says of its module: ``Import``, ``Brought`` and
    ``uses.UseStatement`` all say it.
    """

    @property
    def module(self) -> str: ...

    @property
    def nature(self) -> str: ...


class SourceReader[Value]:
    """
    What ``read`` gives for a node, kept with the node.

    ``read`` may ask nothing but the source that holds the node. A source that
    no pass changes keeps its tree (see ``syntax.parse_fortran``), and with it
    what was read: only a source whose text changed is read again.
    What depends on other sources too, a ``Resolver`` keeps.
    """

    # The attribute of a node that holds what readers gave for it, by reader.
    _KEPT = "ftc_readings"

    def __init__(self, read: Callable[[Base], Value]):
        self._read = read

    def read(self, node: Base) -> Value:
        """Read what ``read`` gives for ``node``, the first time it is asked."""
        owner, readings = vars(node).get(self._KEPT, (None, {}))
        if owner is not node:
            # A copy of a node has its attributes, but may be changed.
            readings = {}
            vars(node)[self._KEPT] = node, readings

        if self not in readings:
            readings[self] = self._read(node)
        return readings[self]


class _Kept[Value](NamedTuple):
    """What was read of a node, and a weak reference to the node."""

    node: weakref.ReferenceType[Base]
    value: Value


class NodeCache[Value]:
    """
    What ``read`` gives for the nodes asked about last, by node, where it
    depends on more than the source of the node (see ``SourceReader``).

    It keeps no node alive: a tree that nothing else holds is freed.
    """

    def __init__(self, read: Callable[[Base], Value]):
        self._read = read
        self._kept: OrderedDict[int, _Kept[Value]] = OrderedDict()

    def read(self, node: Base) -> Value:
        """Read what ``read`` gives for ``node``, the first time it is asked."""
        key = id(node)
        kept = self._kept.get(key)
        if kept is not None and kept.node() is node:
            self._kept.move_to_end(key)
            return kept.value

        value = self._read(node)
        self._kept[key] = _Kept(weakref.ref(node), value)
        if len(self._kept) > _KEPT_NODES:
            self._kept.popitem(last=False)
        return value


# What each scope names, and what each module lets others see.
_SCOPE_NAMES = SourceReader(_read_scope_names)
_ACCESS = SourceReader(read_access)


def read_scope_names(node: Base) -> ScopeNames:
    """Read what a scope names (see ``ScopeNames``)."""
    return _SCOPE_NAMES.read(node)


# What USE statements bring as each name, and as the name of a type.
_Found = dict[tuple[str, bool], Origins | None]


class _Module(NamedTuple):
    """What a module names, and what it lets the scopes that use it see."""

    names: ScopeNames
    access: Access


def _names_without_declaring(module: _Module, name: str) -> bool:
    """
    Tell whether a module names ``name`` where it neither declares it nor
    brings it: a PUBLIC or PRIVATE statement, or a NAMELIST group, makes it a
    variable of the module.
    """
    return name in module.access.named or name in module.names.listed


def _lower_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    return tuple(pattern.lower() for pattern in patterns)


class Resolver:
    """
    The modules of a project's sources, and what a name means in a scope of
    them.

    A module is read the first time that a lookup leads into it.
    What the resolver keeps of a module is what it names, not its tree: one
    may answer for the whole of a preparation.
    """

    def __init__(
        self,
        find_module_node: Callable[[str], Base | None],
        outside_patterns: Iterable[str] | None = None,
    ):
        # The node of the module of a lower-case name, or None where no source
        # holds one.
        self._find_module_node = find_module_node

        # The patterns of the names that a module that no source holds may
        # bring by a USE statement that lists none, in lower case: ``mpi_*``
        # (see ``change_summaries.summarize_changes``).
        # None where the resolver does not know them: it may bring any name.
        self._outside_patterns = (
            None
            if outside_patterns is None
            else _lower_patterns(outside_patterns)
        )

        # Whether a source holds each module, by its name.
        self._held: dict[str, bool] = {}

        # What each module names and lets the scopes that use it see, by its
        # name.
        self._modules: dict[str, _Module] = {}

        # What the USE statements of the scopes asked about last bring as each
        # name.
        self._brought = NodeCache[_Found](lambda node: {})

        # What a USE statement of each module brings as each name, and whether
        # it may bring names that the sources do not show, once asked.
        self._offered: dict[tuple[str, str, bool], Origins | None] = {}
        self._unknown: dict[str, bool] = {}
        self._may_bring_intrinsic = may_bring_intrinsic_name
        self._skips_unknown = False

    def copy_with_lookup_rules(
        self,
        *,
        may_bring_intrinsic: Callable[
            [str, str], bool
        ] = may_bring_intrinsic_name,
        skips_unknown: bool = False,
        outside_patterns: Iterable[str] | None = None,
    ) -> Resolver:
        """
        Apply lookup rules through re-exports, and the patterns of ``read``.

        With ``skips_unknown``, ``find_origins`` lists the meanings that the
        sources show also where they do not show all. It is for a caller that
        asks what a name may mean, never for one that asks what it means.

        Share what was read of each module, but keep answers for this rule
        separate from other lookups.
        """
        resolver = copy(self)
        resolver._may_bring_intrinsic = may_bring_intrinsic
        resolver._skips_unknown = skips_unknown
        if outside_patterns is not None:
            resolver._outside_patterns = _lower_patterns(outside_patterns)
        resolver._brought = NodeCache(lambda node: {})
        resolver._offered = {}
        return resolver

    @classmethod
    def read(
        cls, texts: Iterable[str], outside_patterns: Iterable[str] | None = None
    ) -> Resolver:
        """
        Make the resolver of the modules that the sources ``texts`` hold, each
        parsed when a lookup first leads into it.

        ``outside_patterns`` are the patterns of the only names that a module
        that no source holds brings: ``MPI_*`` (see
        ``change_summaries.summarize_changes``). Where they are not given, it
        may bring any.
        """
        holding = map_held_modules({text: text for text in texts})

        def find_module_node(module: str) -> Base | None:
            if module not in holding:
                return None

            # The whole source: the tree of a text that the passes read is
            # parsed once.
            for item in parse_fortran(holding[module][0]).content:
                if (
                    kind_of(item) == "Module"
                    and get_module_name(item) == module
                ):
                    return item
            return None

        return cls(find_module_node, outside_patterns)

    def find_module(self, module: str) -> Base | None:
        """
        Find the node of ``module``; None where no source of the project holds
        it.
        """
        node = self._find_module_node(module)
        self._held[module] = node is not None
        return node

    def _holds(self, module: str) -> bool:
        """Tell whether a source of the project holds ``module``."""
        if module not in self._held:
            self.find_module(module)
        return self._held[module]

    def find_used(self, used: UsedModule) -> Base | None:
        """
        Find the node of the module of the sources that a USE statement means.

        Returns None where the statement says INTRINSIC (see
        ``uses.may_mean_source``), and where no source holds the module.
        """
        return (
            self.find_module(used.module)
            if may_mean_source(used.nature)
            else None
        )

    def _uses_held(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement means a module that a source holds (see
        ``find_used``).
        """
        return may_mean_source(used.nature) and self._holds(used.module)

    def means_intrinsic_module(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement means an intrinsic module of the
        standard, not one that a source holds (see
        ``uses.is_intrinsic_module``).
        """
        return not self._uses_held(used) and is_intrinsic_module(
            used.module, used.nature
        )

    def may_bring_any_name(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement without ONLY may bring any name: one of a
        module that no source holds and whose names no standard fixes.
        """
        return not (
            self._uses_held(used)
            or used.module == OPENMP_MODULE
            or self.means_intrinsic_module(used)
        )

    def _read_module(self, module: str) -> _Module | None:
        """
        Read what ``module`` names and lets the scopes that use it see; None
        where no source of the project holds it.
        """
        if module not in self._modules:
            node = self.find_module(module)
            if node is None:
                return None

            self._modules[module] = _Module(
                read_scope_names(node), _ACCESS.read(node)
            )
        return self._modules[module]

    def find_meaning(
        self, chain: Iterable[Base], name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what the lower-case ``name`` means in the first scope of
        ``chain``, which the scopes after it hold: a routine, then the routine
        or module around it, and so on.

        The innermost scope that names the name decides (see
        ``find_in_scope``).
        Where none does, a namelist object is an implicit variable of the
        innermost scope that lists it (see ``ScopeNames.listed``).
        """
        listing: Base | None = None
        for node in chain:
            found = self.find_in_scope(node, name, type_name=type_name)
            if found is not None:
                return found
            if listing is None and name in read_scope_names(node).listed:
                listing = node
        if listing is not None:
            return Declared(module=None, name=name, node=listing)
        return None

    def find_construct_naming(self, name: str, at: Base) -> Base | None:
        """
        Find the innermost construct around the node ``at`` that gives the
        lower-case ``name`` a meaning (see ``list_constructs_at``).

        Returns None where the routine or a scope around it does.
        """
        return next(
            (
                construct
                for construct in list_constructs_at(at)
                if self.find_in_scope(construct, name) is not None
            ),
            None,
        )

    def find_in_scope(
        self, node: Base, name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what a scope makes ``name``: what it names itself, else what its
        USE statements bring, else, where it includes a file, a meaning that
        the sources do not show.

        Returns None where the scope does not name the name: it means what an
        outer scope means by it.
        A namelist object that no USE statement brings is named by no scope
        here (see ``find_meaning``).
        A ``type_name`` is looked for past a generic interface of its name,
        which may give a derived type of another scope its constructor
        (Fortran 2018, 15.4.3.4.1).
        """
        return _resolve(self._find_origins_at(node, name, type_name))

    def _find_origins_at(
        self, node: Base, name: str, type_name: bool
    ) -> Origins | None:
        """Find the meanings in the scope of ``node``."""
        return self._find_origins_in(
            read_scope_names(node),
            Declared(module=None, name=name, node=node),
            type_name=type_name,
            known=self._brought.read(node),
        )

    def find_origins(
        self, chain: Iterable[Base], name: str, *, type_name: bool = False
    ) -> Origins | None:
        """
        Find each meaning that the lower-case ``name`` may have in the first
        scope of ``chain`` (see ``Origins``), looked for as ``find_meaning``
        does, also a ``type_name`` (see ``find_in_scope``).

        A scope where only modules that no source holds may bring the name
        leaves it to the scopes around: they decide where those modules bring
        no such name.
        Where they do not, that name hides what a scope around declares (see
        ``Origins.hidden``).
        Returns None where the sources do not show what it may mean: an INCLUDE
        line, an ASYNCHRONOUS statement, or a name that a USE statement lists
        where its module offers none.
        """
        origins = _EMPTY
        listing: Declared | None = None
        for node in chain:
            found = self._find_origins_at(node, name, type_name)
            if found is None:
                return None

            if found.declared:
                if origins.outside_names:
                    found = found._replace(hidden=True)
                return origins.join(found)
            origins = origins.join(found)
            if listing is None and name in read_scope_names(node).listed:
                listing = Declared(module=None, name=name, node=node)
        if listing is not None:
            return origins.join(Origins((listing,)))
        return origins

    def find_visible_declaration(
        self, chain: Iterable[Base], name: str
    ) -> Resolution:
        """
        Find the one visible declaration of a variable in the sources, also
        where a module that no source holds may bring the name into the same
        scope: a valid reference cannot have two meanings there.

        Returns None where no scope names the name or an intrinsic module brings
        it, and UNKNOWN where such a module may bring another meaning.
        """
        origins = self.find_origins(chain, name)
        if origins is None or origins.hidden:
            return UNKNOWN
        if len(origins.declared) == 1:
            return origins.declared[0]
        if origins.is_empty() or origins.is_intrinsic():
            return None
        return UNKNOWN

    def _find_origins_in(
        self,
        names: ScopeNames,
        own: Declared,
        *,
        type_name: bool,
        known: _Found | None = None,
    ) -> Origins | None:
        """
        Find the meanings in one scope, where a local name means ``own``.

        ``known`` keeps what the scope's USE statements bring.
        """
        name = own.name
        constructor = (
            type_name and name in names.generics and name not in names.types
        )
        if name in names.named and not constructor:
            return Origins((own,))
        if name in names.undecided:
            return None

        known = {} if known is None else known
        key = name, type_name
        if key not in known:
            known[key] = self.find_brought_origins(
                names.imports, name, type_name=type_name
            )
        found = known[key]
        if names.includes and found is not None and found.is_empty():
            return None
        return found

    def find_brought_origins(
        self, imports: Iterable[Import], name: str, *, type_name: bool = False
    ) -> Origins | None:
        """Find each meaning that USE statements may bring as ``name``."""
        if not imports:
            return _EMPTY

        origins = _EMPTY
        listed: tuple[str, str] | None = None
        for brought in list_brought_from(imports, name):
            module, original = brought.module, brought.original_name
            if self._uses_held(brought):
                found = self._find_offered_origins(
                    module, original, type_name=type_name
                )
            elif self.means_intrinsic_module(brought):
                # The operators of these modules take types of their own.
                found = (
                    Origins(intrinsic_names=frozenset({brought}))
                    if self._may_bring_intrinsic(module, original)
                    or (brought.listed and is_operation(original))
                    else _EMPTY
                )
            else:
                found = (
                    Origins(outside_names=frozenset({brought}))
                    if brought.listed
                    or self._may_bring_outside(module, original)
                    else _EMPTY
                )

            # A module offers nothing of a name that an ONLY list names, or
            # does not show what it offers.
            if found is None or brought.listed and found.is_empty():
                if self._skips_unknown:
                    continue
                return None

            origins = origins.join(found)
            if brought.listed and not self.means_intrinsic_module(brought):
                if listed is not None and listed != (module, original):
                    origins = origins._replace(conflicting_lists=True)
                listed = module, original
        return origins

    def _may_bring_outside(self, module: str, name: str) -> bool:
        """
        Tell whether a USE statement that lists no names may bring ``name``
        from ``module``, which no source holds (see ``__init__``).
        """
        if module == OPENMP_MODULE:
            return name.startswith(OPENMP_PREFIXES)

        # The patterns are those of names.
        if is_operation(name):
            return True
        return self._outside_patterns is None or any(
            fnmatchcase(name, pattern) for pattern in self._outside_patterns
        )

    def _find_offered_origins(
        self, module: str, name: str, *, type_name: bool
    ) -> Origins | None:
        """Find the meanings a held module makes accessible."""
        key = module, name, type_name
        if key in self._offered:
            return self._offered[key]

        read = self._read_module(module)
        if read is None:
            return _EMPTY
        if read.names.includes:
            found = None
        elif not read.access.shows(name):
            found = _EMPTY
        else:
            self._offered[key] = _CYCLE
            found = self._find_within(
                read, Declared(module, name), type_name=type_name
            )

            if found is not None and found.cyclic:
                # The answer depends on where the lookup started.
                del self._offered[key]
                return found

        self._offered[key] = found
        return found

    def _find_within(
        self, read: _Module, own: Declared, *, type_name: bool
    ) -> Origins | None:
        """Find the meanings within a module, including implicit variables."""
        found = self._find_origins_in(read.names, own, type_name=type_name)
        if (
            found is not None
            and found.is_empty()
            and _names_without_declaring(read, own.name)
        ):
            return Origins((own,), cyclic=found.cyclic)
        return found

    def is_generic(self, found: Declared) -> bool:
        """
        Tell whether the scope that names a name gives it a generic interface.
        """
        if found.node is not None:
            return found.name in read_scope_names(found.node).generics

        module = self._read_module(found.module or "")
        return module is not None and found.name in module.names.generics

    def find_declaring_node(self, found: Declared) -> Base:
        """
        Find the node of the scope that names a name: the scope asked about,
        or the module.
        """
        node = (
            found.node
            if found.node is not None
            else self.find_module(found.module or "")
        )
        if node is None:
            raise ValueError(f"Expected a source to hold {found.module}")
        return node

    def list_namelist_objects(self, found: Declared) -> frozenset[str] | None:
        """
        List the objects of the namelist group that a scope names.

        They are named as that scope names them: ``k`` and ``x`` after
        ``namelist /settings/ k, x``.

        Returns None where the scope gives the name no namelist group.
        """
        return read_scope_names(self.find_declaring_node(found)).namelists.get(
            found.name
        )

    def may_bring_unknown_names(self, imports: Iterable[Import]) -> bool:
        """
        Tell whether USE statements without ONLY may bring names that the
        sources do not show: those of a module that no source holds, of one
        that includes a file, or of one that passes such names on.
        """
        return any(
            self.may_bring_any_name(statement)
            or (
                self._uses_held(statement)
                and self._offers_unknown_names(statement.module)
            )
            for statement in imports
            if not statement.only
        )

    def _offers_unknown_names(self, module: str) -> bool:
        """
        Tell whether a USE statement of ``module``, one that the sources hold,
        may bring names that the sources do not show.

        A module that is PRIVATE by default passes on only the names that it
        lists.
        """
        if module not in self._unknown:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._unknown[module] = False

            read = self._read_module(module)
            self._unknown[module] = read is not None and (
                read.names.includes
                or (
                    read.access.public
                    and self.may_bring_unknown_names(read.names.imports)
                )
            )
        return self._unknown[module]

    def find_brought(
        self, imports: Iterable[Import], name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what USE statements bring as ``name``.

        A statement of a module that no source holds, and that is no intrinsic
        module, brings a name that it lists, and one that the patterns of
        ``__init__`` match: what the sources do not show.
        It brings no other name, which is looked for in the other statements
        and in an outer scope.
        One that lists the name decides, also where the sources do not show
        what the name is.
        An intrinsic module brings no name of the sources, only its own (see
        ``uses.may_bring_intrinsic_name``): any other name is looked for in an
        outer scope.
        Returns None where the statements bring no such name.
        """
        return _resolve(
            self.find_brought_origins(imports, name, type_name=type_name)
        )

    def find_within(
        self, module: str, name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what ``module`` itself means by ``name``, public or not: what it
        names, or what its USE statements bring.

        A name that only a PUBLIC or PRIVATE statement or a namelist group of
        the module names is a variable of the module that no type declaration
        declares.
        Returns None where the sources hold no such module, and where it does
        not name the name.
        """
        read = self._read_module(module)
        if read is None:
            return None

        return _resolve(
            self._find_within(read, Declared(module, name), type_name=type_name)
        )

    def is_exported(self, module: str, name: str) -> bool:
        """Tell whether a held module makes a name accessible."""
        read = self._read_module(module)
        return read is not None and read.access.shows(name.lower())

    def list_offered(
        self,
        module: str,
        *,
        local: Callable[[str], Iterable[str]] | None = None,
    ) -> frozenset[str]:
        """
        List the names that a USE statement of ``module`` without ONLY may
        bring: those that the module names or that its USE statements bring,
        where it lets the scopes that use it see them.

        ``local`` can supply the names of interest in each module, such as
        its bindings and the intrinsic kind constants it uses.
        A name of the list may still mean nothing that the sources show (see
        ``find_within``).
        """
        offered: dict[str, frozenset[str]] = {}

        def collect(used: str) -> frozenset[str]:
            if used in offered:
                return offered[used]

            # Stop cycles and enumerate each module of a diamond only once.
            offered[used] = frozenset()
            read = self._read_module(used)
            if read is None:
                return offered[used]

            own = (
                local(used)
                if local is not None
                else (*read.names.named, *read.names.listed, *read.access.named)
            )
            names = {*own, *list_listed_names(read.names.imports)}
            for source in list_whole_uses(read.names.imports):
                names.update(collect(source))
            offered[used] = frozenset(
                name for name in names if read.access.shows(name)
            )
            return offered[used]

        return collect(module)
