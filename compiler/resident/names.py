"""What the names in a procedure stand for: its own declarations, its hosts', and those of the modules it uses.

The passes that rewrite statements ask whether a name is a scalar or an array,
of which rank, and with which attributes. ``Names`` answers for one procedure
from the project's sources; ``Unchanged`` says why something cannot be told,
and with it why a statement stays as it is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property
from typing import NamedTuple, TypeVar

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    children_of,
    kind_of,
    parse_fortran,
    part_of,
    required_part,
)
from compiler.resident.editing import top_level_parts
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    declarations_of,
    dummy_names,
    heading_of,
    normalized,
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
# Statements that give a name a shape or storage outside its type declaration.
ELSEWHERE = frozenset(
    {
        "Dimension_Stmt",
        "Allocatable_Stmt",
        "Pointer_Stmt",
        "Target_Stmt",
        "Common_Stmt",
        "Equivalence_Stmt",
    }
)
# The line that opens a module, with the module's name.
_MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")
# What makes a variable more than storage of one call of its procedure.
_LASTING = re.compile(r"\b(allocatable|pointer|target|save)\b")
# The type of an object of a derived type, as a normalized declaration writes it, with the name of the type.
_DERIVED = re.compile(r"(?:type|class)\((\w+)\)")
# Where a name is declared: in a module, by its name, or in the procedure or its hosts (None), and its declaration.
Located = tuple[str | None, Declaration]


class _Import(NamedTuple):
    """A USE statement: its module, whether it has ONLY, and the names it brings, each with its name there."""

    module: str
    only: bool
    names: dict[str, str]


class DerivedType(NamedTuple):
    """What a derived type declares of its components, and the lower-case name of the type it extends, if any."""

    components: dict[str, Declaration]
    parent: str | None


class _Module(NamedTuple):
    """What a module offers: its variables (None for a name given a shape or storage outside a type declaration,
    of which nothing is told), its USE statements and its derived types."""

    variables: dict[str, Declaration | None]
    imports: list[_Import]
    types: dict[str, DerivedType]


# What a module is asked for by name, the declaration of a variable or a derived type, and what picks the table
# of a module that holds those.
_Offered = TypeVar("_Offered", Declaration, DerivedType)
_Table = Callable[[_Module], Mapping[str, _Offered | None]]


class Unchanged(Exception):
    """Why a statement stays as it is."""


def subscripts_of(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return (
        list(listed.items)
        if kind_of(listed) == "Section_Subscript_List"
        else [listed]
    )


def _shaped_elsewhere(node: Base) -> set[str]:
    """The lower-case names that statements of a scope give a shape or storage outside a type declaration."""
    return {
        str(name).lower()
        for statement in children_of(part_of(node, "Specification_Part"))
        if kind_of(statement) in ELSEWHERE
        for name in walk(statement)
        if kind_of(name) == "Name"
    }


def types_of(node: Base) -> dict[str, DerivedType]:
    """The derived types that the specifications of a scope define, by lower-case name."""
    found: dict[str, DerivedType] = {}
    for definition in children_of(part_of(node, "Specification_Part")):
        if kind_of(definition) != "Derived_Type_Def":
            continue
        statement = required_part(definition, "Derived_Type_Stmt")
        extended = re.search(
            r"(?i)\bextends\s*\(\s*(\w+)\s*\)", str(statement.items[0] or "")
        )
        found[str(statement.items[1]).lower()] = DerivedType(
            declarations_of(definition),
            extended[1].lower() if extended else None,
        )
    return found


def imports_of(node: Base) -> list[_Import]:
    """The USE statements of a scope."""
    found: list[_Import] = []
    for statement in children_of(part_of(node, "Specification_Part")):
        if kind_of(statement) != "Use_Stmt":
            continue
        _nature, _colons, module, only, listed = statement.items
        names: dict[str, str] = {}
        for item in listed.items if listed is not None else ():
            # Operators and assignments are no names of variables.
            local, there = (
                (str(item.items[1]), str(item.items[2]))
                if kind_of(item) == "Rename"
                else (str(item), str(item))
            )
            if re.fullmatch(r"\w+", local) and re.fullmatch(r"\w+", there):
                names[local.lower()] = there.lower()
        found.append(
            _Import(
                str(module).lower(), "ONLY" in str(only or "").upper(), names
            )
        )
    return found


class Modules:
    """What the modules of a project declare, read from their sources when a name is looked for."""

    read: dict[str, _Module | None]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read = own, others, {}

    @cached_property
    def _opened(self) -> dict[str, list[str]]:
        """The texts that open a module of each lower-case name: this source alone where it does, else the others."""
        opened: dict[str, list[str]] = {}
        mine = {name.lower() for name in _MODULE_LINE.findall(self.own)}
        for name in mine:
            opened[name] = [self.own]
        for text in self.others:
            for name in dict.fromkeys(
                name.lower() for name in _MODULE_LINE.findall(text)
            ):
                if name not in mine:
                    opened.setdefault(name, []).append(text)
        return opened

    def _module(self, module: str) -> _Module | None:
        if module not in self.read:
            self.read[module] = None
            for text in self._opened.get(module, ()):
                # The whole source: the tree of a text that the passes read is parsed once.
                node = next(
                    (
                        item
                        for item in parse_fortran(text).content
                        if kind_of(item) == "Module"
                        and str(
                            required_part(item, "Module_Stmt").items[1]
                        ).lower()
                        == module
                    ),
                    None,
                )
                if node is None:
                    continue
                self.read[module] = _Module(
                    {
                        **declarations_of(node),
                        **dict.fromkeys(_shaped_elsewhere(node)),
                    },
                    imports_of(node),
                    types_of(node),
                )
                break
        return self.read[module]

    def offered(
        self,
        module: str,
        name: str,
        table: _Table[_Offered],
        seen: tuple[str, ...] = (),
    ) -> tuple[str, _Offered] | None:
        """What ``module`` offers as ``name`` in ``table``, its own or what it passes on, with the module that
        holds it; None if unknown."""
        entry = self._module(module)
        if entry is None or module in seen:
            return None
        if name in table(entry):
            found = table(entry)[name]
            return None if found is None else (module, found)
        return self.brought(entry.imports, name, table, (*seen, module))

    def brought(
        self,
        imports: Iterable[_Import],
        name: str,
        table: _Table[_Offered],
        seen: tuple[str, ...] = (),
    ) -> tuple[str, _Offered] | None:
        """``offered`` of ``name`` in the modules that USE statements bring it from."""
        for module, there in _sources(imports, name):
            found = self.offered(module, there, table, seen)
            if found is not None:
                return found
        return None


def _sources(
    imports: Iterable[_Import], name: str
) -> Iterator[tuple[str, str]]:
    """The modules that USE statements may bring a name from, each with the name there."""
    for module, only, names in imports:
        if name in names:
            yield module, names[name]
        elif not only and name not in names.values():
            # Not on the list, or renamed away.
            yield module, name


class Names:
    """What the scopes of one procedure declare, and what reaches them from modules."""

    declared: dict[str, Declaration]
    elsewhere: set[str]
    dummies: set[str]

    def __init__(self, scope: Procedure, modules: Modules):
        self.declared, self.elsewhere = {}, set()
        self.modules = modules
        # Innermost first: the procedure's own USE statements, then its hosts'.
        self.imports = [
            item
            for node in (scope.node, *scope.hosts)
            for item in imports_of(node)
        ]
        self.own = declarations_of(scope.node)
        heading = heading_of(scope.node)
        # The arrays of a main program live as long as the run, like a module's.
        self.program = kind_of(heading) == "Program_Stmt"
        # A main program has no arguments.
        self.dummies = set(dummy_names(scope.node))
        self.types: dict[str, DerivedType] = {}
        for node in (*reversed(scope.hosts), scope.node):
            self.declared.update(declarations_of(node))
            self.elsewhere |= _shaped_elsewhere(node)
            self.types.update(types_of(node))

    def find(self, name: str) -> Declaration | None:
        """The declaration of ``name``, or None when the sources do not say."""
        found = self.locate(name)
        return None if found is None else found[1]

    def locate(self, name: str) -> Located | None:
        """The declaration of ``name`` with the module that declares it (None for the procedure and its hosts), or
        None when the sources do not say."""
        name = name.lower()
        if name in self.elsewhere:
            return None
        if name in self.declared:
            return None, self.declared[name]
        return self.modules.brought(
            self.imports, name, lambda entry: entry.variables
        )

    def component(self, path: Sequence[str]) -> Located | None:
        """``locate`` of what a path of names selects: a variable (``a``) or a component of one (``object%a``).

        A component is declared where its type, or a type that it extends, is defined.
        """
        found = self.locate(path[0])
        for name in path[1:]:
            typed = (
                _DERIVED.fullmatch(normalized(found[1].dtype))
                if found is not None
                else None
            )
            found = (
                self._component(found[0], typed[1], name)
                if found is not None and typed is not None
                else None
            )
        return found

    def _component(
        self, module: str | None, type_name: str | None, name: str
    ) -> Located | None:
        """``locate`` of the component ``name`` of a derived type that a module offers or the procedure sees."""
        seen: set[tuple[str | None, str]] = set()
        while type_name is not None and (module, type_name) not in seen:
            seen.add((module, type_name))
            defined = self._derived_type(module, type_name)
            if defined is None:
                return None
            module, derived = defined
            if name in derived.components:
                return module, derived.components[name]
            type_name = derived.parent
        return None

    def _derived_type(
        self, module: str | None, name: str
    ) -> tuple[str | None, DerivedType] | None:
        """The derived type of ``name`` as a module offers it, or as the procedure and its hosts see it (None)."""
        if module is not None:
            return self.modules.offered(module, name, lambda entry: entry.types)
        if name in self.types:
            return None, self.types[name]
        return self.modules.brought(
            self.imports, name, lambda entry: entry.types
        )

    def array(self, name: str) -> bool:
        found = self.find(name)
        return found is not None and found.bounds is not None

    def rank(self, name: str) -> int:
        """The rank of ``name``, 0 for a scalar; raises when the sources do not say."""
        name = name.lower()
        found = self.find(name)
        if found is None:
            raise Unchanged(
                f"{name} is not declared in the project's sources with all its attributes"
            )
        if found.bounds is None:
            return 0
        if "pointer" in found.attributes:
            raise Unchanged(
                f"{name} is a pointer and may share storage with another array"
            )
        if "*" in found.bounds:
            raise Unchanged(f"{name} has no declared extent")
        return len(top_level_parts(found.bounds, ","))

    def allocatable(self, name: str) -> bool:
        return "allocatable" in self.find(name).attributes

    def _of_one_call(self, name: str) -> Declaration | None:
        """The declaration of a variable of the procedure's own with no life beyond one call, or None."""
        found = self.own.get(name)
        lasting = (
            found is None
            or name in self.dummies
            or self.program
            or _LASTING.search(found.attributes)
            or found.initialized
        )
        return None if lasting else found

    def private(self, name: str) -> bool:
        """Whether ``name`` is an array of the procedure's own, with no life beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        return self._of_one_call(name.lower()) is not None

    def own_scalar(self, name: str) -> bool:
        """Whether the lower-case ``name`` is a scalar of the procedure's own, with no life beyond one call."""
        found = self._of_one_call(name)
        return found is not None and found.bounds is None
