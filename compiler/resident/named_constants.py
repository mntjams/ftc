"""
The integer named constants of a project's sources, and the value that a name
has in one routine.

Two modules may each declare a constant of one name, with a value of its own.

For example, with

    module kinds
      integer, parameter :: wall = 1, inlet = 4
    end module

    module faces
      use kinds, only: inlet
      integer, parameter :: wall = 2
    contains
      subroutine apply(u)
      ...

the names of ``faces::apply`` have the values ``{"inlet": 4, "wall": 2}``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence

from fparser.two.utils import Base

from compiler.frontend.kind_imports import (
    find_kind_in_scope,
    make_import_resolver,
)
from compiler.frontend.kinds import KindScope
from compiler.frontend.resolver import (
    Declared,
    NodeCache,
    Resolver,
    Unknown,
    list_listed_names,
    list_specification_statements,
    list_whole_uses,
)
from compiler.frontend.syntax import (
    find_index_of,
    kind_of,
    list_constant_names,
    list_enumerators,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.source_analysis.editing import INTEGER_LITERAL
from compiler.source_analysis.routines import (
    Routine,
    find_entity_bounds,
    find_entity_initializer,
    list_referenced_names,
    list_type_declarations,
    read_entity_name,
)

# The value of each name that a scope declares by a type declaration: that of
# an integer named constant whose value is an integer literal, else None.
_Values = dict[str, int | None]


def _read_values(node: Base) -> _Values:
    """
    Read the value of each name that a module or a routine declares by a type
    declaration.

    For ``integer, parameter :: west = 1, east = west + 1``: ``west`` is 1 and
    ``east`` None, as is each name that is no integer named constant, such as a
    variable.
    """
    values: _Values = {}
    for declaration in list_type_declarations(node):
        attributes = [item.lower() for item in declaration.attributes]
        constant = (
            declaration.dtype.lower().startswith("integer")
            and "parameter" in attributes
        )

        # An array, by a DIMENSION attribute or by bounds of its own, has no one
        # value.
        shaped = any(item.startswith("dimension") for item in attributes)
        for entity in declaration.entities:
            initializer = find_entity_initializer(entity)
            value = (
                "" if initializer is None else str(initializer).replace(" ", "")
            )
            scalar = not shaped and find_entity_bounds(entity) is None
            values[read_entity_name(entity)] = (
                int(value)
                if constant and scalar and INTEGER_LITERAL.match(value)
                else None
            )
    return values


def collect_constant_names(node: Base) -> frozenset[str]:
    """
    Collect the lower-case names of the named constants of any type that a
    module, a routine or a BLOCK construct declares.

    They are ``m`` and ``k`` for ``real, parameter :: m = 1`` and
    ``parameter (k = 2)``, and the enumerators.
    """
    found = {
        read_entity_name(entity)
        for declaration in list_type_declarations(node)
        if "parameter" in map(str.lower, declaration.attributes)
        for entity in declaration.entities
    }
    for statement in list_specification_statements(node):
        if kind_of(statement) == "Parameter_Stmt":
            found.update(list_constant_names(statement))
        elif kind_of(statement) == "Enum_Def":
            found.update(list_enumerators(statement))
    return frozenset(found)


class IntegerConstants:
    """
    The integer named constants of a project's modules, each read where it is
    declared.
    """

    def __init__(self, resolver: Resolver):
        self.resolver = resolver
        self._import_resolver = make_import_resolver(resolver)

        # The values that the scopes asked about last declare.
        self._values = NodeCache(_read_values)

        # The names of the constants of any type that they declare.
        self._constant_names = NodeCache(collect_constant_names)

    def find_values(self, routine: Routine) -> Mapping[str, int]:
        """
        Find the value of each integer named constant that a routine sees, by
        lower-case name.

        A name means what ``resolver.Resolver.find_meaning`` says, and has the
        value of its integer named constant there.
        A name whose value is not known stands for no constant, and hides the
        name of an outer scope all the same: a variable, a constant whose value
        is no literal, a name that two USE statements bring from two entities,
        or one that a module which no source holds may bring.
        """
        return _SeenValues(self, routine.chain)

    def find_value(self, chain: Sequence[Base], name: str) -> int | None:
        """
        Find the value of the integer named constant that the lower-case
        ``name`` means in the first scope of ``chain``, which the scopes after
        it hold (see ``resolver.Resolver.find_meaning``).

        Returns None where it means none, or one whose value is no integer
        literal.
        """
        found = self.resolver.find_declared(chain, name)
        if found is None:
            return None

        node = self.resolver.find_declaring_node(found)
        return self._values.read(node).get(found.name)

    def evaluate_bound(self, bound: Base, routine: Routine) -> int | None:
        """
        Evaluate an array bound that a routine declares, if it is constant.

        With ``integer, parameter :: k = 2 * 3`` it is 7 for ``k + 1``.
        It reads what ``numerical.evaluate_constant_bounds`` reads for a
        **Private array**: ``max(2, 3)`` has no value for either. A name that a
        module outside the sources may bring has none here.
        """
        return self._evaluate(bound, routine.chain, frozenset())

    def may_be_constant(self, bound: Base, routine: Routine) -> bool:
        """
        Tell whether an array bound that a routine declares may be constant,
        with a value that ``evaluate_bound`` gives or without one.

        ``max(2, 3)`` is, and ``n`` is not where it is a variable. A bound that
        names a variable counts as none even where it asks only for a constant
        size, as ``size(table)`` may. A name that a module outside the sources
        may bring may be a constant.
        """
        return all(
            found.name
            in self._constant_names.read(
                self.resolver.find_declaring_node(found)
            )
            for name in list_referenced_names(bound)
            if (found := self.resolver.find_declared(routine.chain, name))
        )

    def _evaluate(
        self,
        expression: Base,
        chain: Sequence[Base],
        active: frozenset[tuple[int, str]],
    ) -> int | None:
        """
        Evaluate an integer constant expression in the first scope of
        ``chain``, if known.

        ``active`` are the named constants, each by its scope's identity and
        its name, whose values need this one.
        """
        kinds = KindScope()
        for name in set(list_referenced_names(expression)):
            found = self._find_meaning(name, chain)
            value = None
            if isinstance(found, Declared):
                node = self.resolver.find_declaring_node(found)
                key = id(node), found.name
                specification = list(list_specification_statements(node))
                initializer = KindScope(specification).values.get(found.name)
                if isinstance(initializer, Base) and key not in active:
                    # A module's constant sees that module alone.
                    visible = (
                        (node,)
                        if found.module
                        else chain[find_index_of(chain, node) :]
                    )
                    value = self._evaluate(initializer, visible, active | {key})
            else:
                value = found
            kinds.values[name] = value

        # The error is dropped, so it needs no place in a source.
        try:
            return kinds.evaluate_constant(
                expression, SourceLocation(FileLine(""), ())
            )
        except CompilationError:
            return None

    def _find_meaning(
        self, name: str, chain: Sequence[Base]
    ) -> Declared | int | None:
        """
        Find the declaration or the intrinsic module's kind that ``name`` means
        in the first scope of ``chain``.

        Returns None where no scope has the name, or it is UNKNOWN (see
        ``find_kind_in_scope``).
        """
        for node in chain:
            found = find_kind_in_scope(self._import_resolver, node, name)
            if found is not None:
                return None if isinstance(found, Unknown) else found
        return None

    def list_seen(self, chain: Sequence[Base]) -> Iterator[str]:
        """
        List the names that the first scope of ``chain`` may see a named
        constant by: those that the scopes name, and those that their USE
        statements may bring.
        """
        for node in chain:
            names = self.resolver.find_scope_names(node)
            yield from names.named
            yield from list_listed_names(names.imports)
            for module in list_whole_uses(names.imports):
                yield from self.resolver.list_offered(module)


class _SeenValues(Mapping[str, int]):
    """
    The values of the integer named constants that a routine sees, each found
    when it is asked for.
    """

    def __init__(self, constants: IntegerConstants, chain: Sequence[Base]):
        # The routine, then the scopes that hold it.
        self._constants, self._chain = constants, chain

        self._found: dict[str, int | None] = {}

    def __getitem__(self, name: str) -> int:
        if name not in self._found:
            self._found[name] = self._constants.find_value(self._chain, name)

        value = self._found[name]
        if value is None:
            raise KeyError(name)
        return value

    def __iter__(self) -> Iterator[str]:
        return (
            name
            for name in dict.fromkeys(self._constants.list_seen(self._chain))
            if name in self
        )

    def __len__(self) -> int:
        return sum(1 for _name in self)


# The constants of sources that hold no modules: a routine sees only those of
# its own scopes.
NO_CONSTANTS = IntegerConstants(Resolver(lambda module: None))


def collect_integer_constants(texts: Iterable[str]) -> IntegerConstants:
    """
    Make the reader of the integer named constants of the modules in
    ``texts``, which reads a module when a routine first asks for a name of
    it.
    """
    return IntegerConstants(Resolver.read(texts))
