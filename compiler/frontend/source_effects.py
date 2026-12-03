"""Bounded source effects for native calls, independent of numerical lowering.

This analysis never executes bounds or rewrites original calls. Its sections are
conservative whole resources; logical array subscripts are retained as evidence,
not mistaken for physical transfer coordinates. Unknown effects are boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

from fparser.two.utils import Base, walk

from compiler.frontend.lowering import (
    _intrinsic_kind_imports,
    _KindScope,
    _KindValue,
)
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.syntax import (
    children_of,
    declared_type,
    kind_of,
    part_of,
    required_part,
)
from compiler.ir import CompilationError, SourceLocation

if TYPE_CHECKING:
    from compiler.frontend.component_bindings import ComponentSchema
    from compiler.scopes.resident_entries import _BoundProcedures


def _attach_execution_directives(node: Base) -> None:
    """Recover original executable prefixes that fparser stores in specs.

    Move the existing comment nodes, never manufactured spans or directives.
    Only a trailing comment suffix beginning a parallel region qualifies;
    declaration directives and comments separated by declarations stay put.
    All source identities are captured after this parser normalization.
    """
    specification, execution = (
        part_of(node, "Specification_Part"),
        part_of(node, "Execution_Part"),
    )

    def detach_prefixes(parent: Base) -> None:
        if not hasattr(parent, "content"):
            return
        children: list[Base] = []
        for child in parent.content:
            if kind_of(child) in {
                "Block_Nonlabel_Do_Construct",
                "Block_Label_Do_Construct",
                "If_Construct",
                "Associate_Construct",
            }:
                while child.content and kind_of(child.content[0]) == "Comment":
                    children.append(child.content.pop(0))
            detach_prefixes(child)
            children.append(child)
        parent.content[:] = children

    # A previous team's join must not become part of a following loop merely
    # because fparser attached its leading comments there. Preserve the actual
    # comment objects and their order before recording original-source roles.
    if execution is not None:
        detach_prefixes(execution)
    if specification is None or execution is None:
        return
    containers: list[tuple[Base, Base]]
    trailing: list[Base]
    containers, trailing = [], []
    for child in reversed(specification.content):
        if kind_of(child) == "Comment":
            containers.append((specification, child))
            trailing.insert(0, child)
        elif kind_of(child) == "Implicit_Part":
            for item in reversed(child.content):
                if kind_of(item) != "Comment":
                    break
                containers.append((child, item))
                trailing.insert(0, item)
            if any(kind_of(item) != "Comment" for item in child.content):
                break
        else:
            break
    directives = [
        str(item).strip().lower()
        for item in trailing
        if str(item).lstrip().lower().startswith("!$omp")
    ]
    if (
        not directives
        or re.match(r"!\$omp\s+parallel(?:\s|$)", directives[0]) is None
    ):
        return
    for parent, comment in containers:
        del parent.content[
            next(
                index
                for index, item in enumerate(parent.content)
                if item is comment
            )
        ]
    specification.content[:] = [
        child
        for child in specification.content
        if kind_of(child) != "Implicit_Part" or child.content
    ]
    execution.content[:0] = trailing


class _AxisRecord(TypedDict):
    kind: str
    source: str
    bounds: list[str | None]


class BindingRecord(TypedDict):
    """What ``Binding.public`` reports of a binding."""

    name: str
    resource: str
    type: str
    kind: int | None
    rank: int
    intent: str | None
    attributes: list[str]
    lower_bounds: tuple[str, ...]
    shape: list[_AxisRecord]


@dataclass
class Binding:
    name: str
    root: str
    dtype: str
    kind: int | None
    rank: int
    intent: str | None = None
    attributes: frozenset[str] = frozenset()
    lower_bounds: tuple[str, ...] = ()
    lower_bound_nodes: tuple[Base | None, ...] = field(default=(), repr=False)
    shape_nodes: tuple[Base, ...] = field(default=(), repr=False)
    declaring_scope: Scope | None = field(
        default=None, repr=False, compare=False
    )
    # The object whose field a component binding is; a binding of no component has none (``hasattr`` tells).
    component_object: Binding = field(init=False, repr=False, compare=False)

    def signature(self) -> tuple[str, int | None, int]:
        return self.dtype, self.kind, self.rank

    def public(self) -> BindingRecord:
        return {
            "name": self.name,
            "resource": self.root,
            "type": self.dtype,
            "kind": self.kind,
            "rank": self.rank,
            "intent": self.intent,
            "attributes": sorted(self.attributes),
            "lower_bounds": self.lower_bounds,
            "shape": [
                {
                    "kind": kind_of(axis),
                    "source": str(axis),
                    "bounds": (
                        [
                            str(axis.items[1])
                            if axis.items[1] is not None
                            else None,
                            "*",
                        ]
                        if kind_of(axis) == "Assumed_Size_Spec"
                        else [
                            str(item) if item is not None else None
                            for item in axis.items
                        ]
                    ),
                }
                for axis in self.shape_nodes
            ],
        }


@dataclass
class Scope:
    module: str
    path: Path
    node: Base
    parent: Scope | None = None
    kinds: _KindScope = field(default_factory=_KindScope)
    bindings: dict[str, Binding] = field(default_factory=lambda: {})
    # The aliases of an ASSOCIATE whose selectors are not followed: inside it they name nothing, neither what the
    # enclosing scopes call so nor a procedure.
    hidden: set[str] = field(default_factory=lambda: set())
    imports: dict[str, tuple[str, str]] = field(default_factory=lambda: {})
    wildcards: list[str] = field(default_factory=lambda: [])
    wildcard_exclusions: dict[str, set[str]] = field(default_factory=lambda: {})
    ambiguous_imports: set[str] = field(default_factory=lambda: set())
    generics: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: {}
    )
    issues: list[str] = field(default_factory=lambda: [])
    default_public: bool = True
    access: dict[str, bool] = field(default_factory=lambda: {})
    externals: set[str] = field(default_factory=lambda: set())
    procedure_arguments: set[str] = field(default_factory=lambda: set())
    # Lexical procedure bindings are distinct from module exports. In
    # particular, equal helper names in two CONTAINS owners must not collide.
    procedures: dict[str, str] = field(default_factory=lambda: {})
    intrinsic_procedures: dict[str, str] = field(default_factory=lambda: {})
    intrinsic_wildcards: set[str] = field(default_factory=lambda: set())
    # The procedure, BLOCK or ASSOCIATE a scope is, as ``module::procedure...``; a module's scope has none.
    qualified: str = field(init=False, repr=False, compare=False)
    # The derived types a scope defines, by name; set by ``component_bindings.register_types``.
    component_types: dict[str, ComponentSchema] = field(
        init=False, repr=False, compare=False
    )

    def constant(self, node: _KindValue) -> int:
        """The value of an INTEGER constant expression of this scope; raises ``CompilationError`` if it has none."""
        return self.kinds.integer(node, SourceLocation(str(self.path)))


@dataclass
class Routine:
    scope: Scope
    arguments: tuple[str, ...]
    execution: Base | None
    qualified: str
    issues: list[str]
    source_kind: str = "module"


# The IEEE procedures that two intrinsic modules export as one: a USE of each under one local name is no ambiguity.
_IEEE_EXCEPTIONS = {
    "ieee_get_halting_mode",
    "ieee_set_halting_mode",
    "ieee_all",
    "ieee_usual",
    "ieee_invalid",
    "ieee_overflow",
    "ieee_divide_by_zero",
    "ieee_underflow",
    "ieee_inexact",
}


def _ieee_export(identity: str) -> str | None:
    """The one identity of an IEEE exception procedure exported by both modules, or None."""
    pieces = identity.split("::")
    if (
        len(pieces) == 3
        and pieces[0] == "$intrinsic"
        and pieces[1] in {"ieee_exceptions", "ieee_arithmetic"}
        and pieces[2] in _IEEE_EXCEPTIONS
    ):
        return "$intrinsic::ieee_exceptions::" + pieces[2]
    return None


# How deep lookups through USE and host association, and helper calls, may nest.
_DEPTH = 8

# What a name of a scope stands for, as the lookup of an intrinsic kind finds it: a binding (by identity), or an
# intrinsic module's kind (the module, the name it exports and the kind).
_Identity = (
    tuple[Literal["binding"], int] | tuple[Literal["intrinsic"], str, str, int]
)
# What a lookup of an intrinsic kind finds: the identities, and whether something blocks the name.
_Lookup = tuple[set[_Identity], bool]
# The lookups of one transaction of ``_import_kinds``, which only immutable declarations decide: the direct
# intrinsic kind imports of a scope, the names a module exports, the intrinsic kind a name of a scope is, the binding
# it is, and the names that kind selectors of a scope read (and, under None, the selectors of each scope).
_KindLookups = tuple[
    dict[int, tuple[Scope, dict[str, set[tuple[str, str, int]]]]],
    dict[tuple[str, frozenset[str]], set[str]],
    dict[tuple[int, str], tuple[Scope, tuple[int | None, bool]]],
    dict[tuple[int, str], tuple[Scope, Binding | None]],
    dict[int | None, Any],
]


class SourceEffects:
    # Set by a consumer: whether a field of the elements of a rank-one array of derived type is one array resource,
    # and whether a fixed scalar field of an element of a native array is native metadata (``component_access``).
    element_fields: bool
    _native_metadata: bool
    # Kept by ``scopes.resident_entries`` once worked out: the last names of all procedures, and what derived types
    # bind (``hasattr`` tells whether it has been).
    procedure_names: set[str]
    bound_procedures: _BoundProcedures

    def __init__(
        self,
        paths: Iterable[Path],
        *,
        operations: int = 4096,
        program_roots: tuple[str, ...] = (),
    ):
        """Analyse the sources at ``paths``.

        ``operations`` bounds the type inspection of one call's actual
        arguments; ``program_roots`` names the main programs (``$program::name``)
        whose bodies are analysed as procedures.
        """
        if operations < 1:
            raise CompilationError("source effect budgets must be positive")
        self.depth_limit, self.procedure_limit, self.operation_limit = (
            _DEPTH,
            1,
            operations,
        )
        self.modules: dict[str, Scope]
        self.routines: dict[str, Routine]
        self.modules, self.routines = {}, {}
        self.functions: set[str] = set()
        self.numerical_helpers: dict[str, Routine] = {}
        # The scope of each statement of a BLOCK or ASSOCIATE construct, by the identity of its node.
        self._source_scopes: dict[int, Scope] = {}
        # The procedure each resolved CALL statement calls, by the identity of its node.
        self.resolved_calls: dict[int, Routine] = {}
        inputs = SourceInputs(paths)
        self.sources = inputs.sources
        # The binding, its scope and its kind selector of each declaration whose kind is evaluated later.
        self.kind_expressions: list[tuple[Binding, Scope, Base]] = []
        if any(
            not name.startswith("$program::")
            or not re.fullmatch(
                r"[a-z][a-z0-9_]*", name.removeprefix("$program::")
            )
            for name in program_roots
        ):
            raise CompilationError(
                "program metadata requires exact named original program roots"
            )
        external_nodes: list[tuple[Path, Base]]
        program_nodes: list[tuple[Path, Base]]
        external_nodes, program_nodes = [], []
        source_nodes = 0
        for filename in inputs.paths:
            tree = inputs.parse(filename)
            for node in children_of(tree):
                if (
                    kind_of(node) == "Main_Program"
                    and (statement := part_of(node, "Program_Stmt")) is not None
                    and "$program::" + str(statement.items[1]).lower()
                    in program_roots
                ):
                    program_nodes.append((filename, node))
                elif kind_of(node) == "Subroutine_Subprogram":
                    external_nodes.append((filename, node))
                elif kind_of(node) == "Function_Subprogram":
                    name = (
                        "$external::"
                        + str(
                            required_part(node, "Function_Stmt").items[1]
                        ).lower()
                    )
                    if name in self.functions:
                        raise CompilationError(
                            "duplicate external source procedure " + name
                        )
                    self.functions.add(name)
            for node in walk(tree):
                source_nodes += isinstance(node, Base)
                if kind_of(node) != "Module":
                    continue
                module = str(
                    required_part(node, "Module_Stmt").items[1]
                ).lower()
                if module in self.modules:
                    raise CompilationError(f"duplicate source module {module}")
                self.modules[module] = Scope(module, filename, node)
        # One bound for the procedures and declarations a lookup may pass: the size of the sources.
        self.procedure_limit = max(1, source_nodes)
        for scope in self.modules.values():
            scope.issues = self._specification(scope)
            if scope.module == "argument":
                scope.issues.append(
                    "source module name argument collides with canonical dummy resources"
                )
        for scope in self.modules.values():
            for node in children_of(
                part_of(scope.node, "Module_Subprogram_Part")
            ):
                if kind_of(node) == "Function_Subprogram":
                    self._register_function(scope, node)
                    continue
                if kind_of(node) != "Subroutine_Subprogram":
                    continue
                self._register_routine(scope, node)
        for filename, node in external_nodes:
            self._register_routine(
                Scope("$external", filename, node), node, source_kind="external"
            )
        for filename, node in program_nodes:
            self._register_program(filename, node)
        # Declarations/imports are now complete. These lookup results depend
        # only on that graph, never on the kind values populated below. Keep
        # them local to this pass; later lexical scopes start fresh.
        kind_import_lookups: _KindLookups = ({}, {}, {}, {}, {})
        try:
            for scope in self.modules.values():
                self._import_kinds(scope, _lookups=kind_import_lookups)
            for routine in self.routines.values():
                self._import_kinds(routine.scope, _lookups=kind_import_lookups)
            for routine in self.numerical_helpers.values():
                self._import_kinds(routine.scope, _lookups=kind_import_lookups)
        finally:
            for lookup in kind_import_lookups:
                lookup.clear()
        for binding, scope, selector in self.kind_expressions:
            # An unresolved kind cannot select a generic overload.
            try:
                binding.kind = scope.constant(selector)
            except CompilationError:
                # The initial local specification may have resolved a direct
                # intrinsic export before the complete module import graph
                # exposed a conflict. Never retain that provisional width.
                binding.kind = None
        from compiler.frontend.component_bindings import register_associates

        for routine in self.numerical_helpers.values():
            register_associates(self, routine)

    def _register_routine(
        self, parent: Scope, node: Base, *, source_kind: str = "module"
    ) -> None:
        _attach_execution_directives(node)
        stmt = required_part(node, "Subroutine_Stmt")
        owner = getattr(parent, "qualified", parent.module)
        qualified = owner + "::" + str(stmt.items[1]).lower()
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError("duplicate source procedure " + qualified)
        child = Scope(
            parent.module,
            parent.path,
            node,
            parent if source_kind != "external" else None,
        )
        child.qualified = qualified
        parent.procedures[str(stmt.items[1]).lower()] = qualified
        arguments = tuple(
            str(argument).lower() for argument in children_of(stmt.items[2])
        )
        issues = parent.issues + self._specification(
            child, arguments, qualified
        )
        # Its internal procedures see what it declares: what is wrong with that is wrong for them.
        child.issues = list(issues)
        routine = Routine(
            child,
            arguments,
            part_of(node, "Execution_Part"),
            qualified,
            issues,
            source_kind,
        )
        self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(child, node)

    def _register_program(self, filename: Path, node: Base) -> None:
        """Retain an original named main frame for metadata and call ownership."""
        statement = part_of(node, "Program_Stmt")
        ending = part_of(node, "End_Program_Stmt")
        # Optional ownership metadata must not reject an unrelated legal main
        # frame that this first named-program slice cannot authenticate.
        if statement is None or ending is None:
            return
        name = str(statement.items[1]).lower()
        if ending.items[1] is not None and str(ending.items[1]).lower() != name:
            return
        _attach_execution_directives(node)
        qualified = "$program::" + name
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError(
                "duplicate original program source " + qualified
            )
        scope = Scope("$program", filename, node)
        scope.qualified = qualified
        issues = self._specification(scope, (), qualified)
        scope.issues = list(issues)
        # Main-program variables have SAVE duration; this supplies neither
        # allocation presence nor an initial payload definition.
        for binding in scope.bindings.values():
            if "parameter" not in binding.attributes:
                binding.attributes |= {"save"}
        issues.append(
            "original program frame supplies metadata/ownership only; no numerical or execution authority"
        )
        routine = Routine(
            scope,
            (),
            part_of(node, "Execution_Part"),
            qualified,
            issues,
            "program",
        )
        self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(scope, node)

    def _register_function(self, parent: Scope, node: Base) -> None:
        _attach_execution_directives(node)
        stmt = required_part(node, "Function_Stmt")
        qualified = (
            getattr(parent, "qualified", parent.module)
            + "::"
            + str(stmt.items[1]).lower()
        )
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError("duplicate source procedure " + qualified)
        self.functions.add(qualified)
        parent.procedures[str(stmt.items[1]).lower()] = qualified
        child = Scope(parent.module, parent.path, node, parent)
        child.qualified = qualified
        arguments = tuple(
            str(argument).lower() for argument in children_of(stmt.items[2])
        )
        issues = parent.issues + self._specification(
            child, arguments, qualified
        )
        child.issues = list(issues)
        prefix_type = next(
            (
                item
                for item in children_of(stmt.items[0])
                if kind_of(item) == "Intrinsic_Type_Spec"
            ),
            None,
        )
        result = str(
            stmt.items[3].items[0]
            if stmt.items[3] is not None
            else stmt.items[1]
        ).lower()
        if prefix_type is not None and result not in child.bindings:
            selector = prefix_type.items[1]
            try:
                base, width = declared_type(
                    prefix_type, child.kinds, SourceLocation(str(child.path))
                )
            except CompilationError:
                base, width = str(prefix_type.items[0]).lower(), None
            binding = Binding(
                result,
                qualified + "::" + result,
                base,
                width,
                0,
                declaring_scope=child,
            )
            child.bindings[result] = binding
            if selector is not None:
                self.kind_expressions.append(
                    (binding, child, selector.items[1])
                )
        self.numerical_helpers[qualified] = Routine(
            child,
            arguments,
            part_of(node, "Execution_Part"),
            qualified,
            issues,
            "internal_function" if parent.parent else "function",
        )
        self._register_internal(child, node)

    def _register_internal(self, parent: Scope, node: Base) -> None:
        for child in children_of(part_of(node, "Internal_Subprogram_Part")):
            if kind_of(child) == "Subroutine_Subprogram":
                self._register_routine(parent, child, source_kind="internal")
            elif kind_of(child) == "Function_Subprogram":
                self._register_function(parent, child)

    @cached_property
    def exception_observers(self) -> tuple[str, ...]:
        """Who calls the intrinsic procedures that read the IEEE exception flags, as ``<procedure> calls <name>``.

        Device arithmetic does not publish the CPU exception flags. Until that
        effect can be represented, even an observer in another configured caller
        conservatively prevents admission of new numerical closures. A user
        procedure with the same spelling is not an intrinsic observer.
        """
        observers: list[str] = []
        for qualified, routine in {
            **self.routines,
            **self.numerical_helpers,
        }.items():
            for node in walk(routine.execution):
                if (
                    kind_of(node) != "Call_Stmt"
                    or kind_of(node.items[0]) != "Name"
                ):
                    continue
                for target in self._candidates(routine.scope, node.items[0]):
                    parts = target.split("::")
                    if (
                        len(parts) == 3
                        and parts[0] == "$intrinsic"
                        and parts[1] in {"ieee_arithmetic", "ieee_exceptions"}
                        and parts[2] in {"ieee_get_flag", "ieee_get_status"}
                    ):
                        observers.append(qualified + " calls " + target)
        return tuple(sorted(set(observers)))

    @staticmethod
    def external_interface(routine: Routine) -> str | None:
        """Why an external procedure's implicit interface is not known well enough to call, or None.

        Available implementation source is not itself an explicit caller
        interface. Descriptor dummies, keyword calls and changed calling
        conventions must wait for a proof of that original interface.
        """
        statement = required_part(routine.scope.node, "Subroutine_Stmt")
        prefix, _name, _arguments, suffix = statement.items
        reason: str | None = None
        if suffix is not None or any(
            str(item).lower() == "elemental" for item in children_of(prefix)
        ):
            reason = "external calling convention requires a proven explicit interface"
        forbidden = {
            "optional",
            "allocatable",
            "pointer",
            "value",
            "contiguous",
            "asynchronous",
            "volatile",
        }
        for name in routine.arguments:
            binding = routine.scope.bindings.get(name)
            if (
                binding is None
                or binding.dtype not in {"real", "integer", "logical"}
                or binding.kind is None
            ):
                reason = (
                    reason
                    or "external formal type requires a proven explicit interface"
                )
            elif binding.attributes & forbidden or any(
                kind_of(axis) != "Explicit_Shape_Spec"
                and not (
                    kind_of(axis) == "Assumed_Size_Spec"
                    and index == binding.rank - 1
                )
                for index, axis in enumerate(binding.shape_nodes)
            ):
                reason = (
                    reason
                    or "external descriptor or shape requires a proven explicit interface"
                )
        return reason

    def _import_kinds(
        self,
        scope: Scope,
        active: frozenset[int] = frozenset(),
        *,
        _lookups: _KindLookups | None = None,
    ) -> None:
        if _lookups is None:
            lookups: _KindLookups = ({}, {}, {}, {}, {})
            try:
                return self._import_kinds(scope, active, _lookups=lookups)
            finally:
                for lookup in lookups:
                    lookup.clear()
        if id(scope) in active:
            return
        active = active | {id(scope)}
        imported: list[tuple[str, str, str]] = []
        # No completed-scope/kind-value memo: recursive imports retain their
        # original order and active-cycle behavior. Only immutable declaration
        # lookups are shared within this synchronous import transaction.
        (
            direct_cache,
            export_cache,
            intrinsic_cache,
            binding_cache,
            selector_cache,
        ) = _lookups
        lookups = (
            direct_cache,
            export_cache,
            intrinsic_cache,
            binding_cache,
            selector_cache,
        )

        def selectors(target: Scope) -> frozenset[str]:
            # Index declaration ownership once, without evaluating or walking
            # another scope's expressions. Name traversal stays lazy and in
            # the original first-demand order for each exact owner.
            if None not in selector_cache:
                owners: dict[int, tuple[Scope, list[Base]]] = {}
                for _binding, owner, expression in self.kind_expressions:
                    owners.setdefault(id(owner), (owner, []))[1].append(
                        expression
                    )
                selector_cache[None] = owners
            key = id(target)
            if key not in selector_cache:
                owner = selector_cache[None].get(key)
                expressions = () if owner is None else owner[1]
                names = frozenset(
                    str(node).lower()
                    for expression in expressions
                    for node in walk(expression)
                    if kind_of(node) == "Name"
                )
                selector_cache[key] = target, names
            return selector_cache[key][1]

        def root_binding(target: Scope, name: str) -> Binding | None:
            # Only complete roots (empty visited set) are reusable. Recursive
            # _binding frames can depend on the active declaration path.
            key = id(target), name
            if key not in binding_cache:
                binding_cache[key] = target, self._binding(target, name)
            return binding_cache[key][1]

        def direct_kinds(target: Scope) -> dict[str, set[tuple[str, str, int]]]:
            key = id(target)
            if key in direct_cache:
                return direct_cache[key][1]
            result: dict[str, set[tuple[str, str, int]]] = {}
            for node in children_of(part_of(target.node, "Specification_Part")):
                for name, identity in _intrinsic_kind_imports(node).items():
                    result.setdefault(name, set()).add(identity)
            direct_cache[key] = target, result
            return result

        def intrinsic_export(
            start: Scope, name: str
        ) -> tuple[int | None, bool]:
            lookup_key = id(start), name
            if lookup_key in intrinsic_cache:
                return intrinsic_cache[lookup_key][1]

            # Intrinsic kinds have no ordinary storage Binding. Follow their
            # exact original module exports without inventing a PARAMETER or
            # selecting one of several distinct/unknown declarations.
            def resolve(
                owner: Scope, spelling: str
            ) -> Generator[tuple[Scope, str], _Lookup, _Lookup]:
                binding = owner.bindings.get(spelling)
                if binding is not None:
                    return {("binding", id(binding))}, False
                if (
                    spelling in owner.ambiguous_imports
                    or spelling in owner.procedures
                    or spelling in owner.generics
                    or spelling in owner.externals
                    or spelling in owner.procedure_arguments
                ):
                    return set(), True
                identities: set[_Identity] = {
                    ("intrinsic", *item)
                    for item in direct_kinds(owner).get(spelling, ())
                }
                blocked = False
                explicit = owner.imports.get(spelling)
                sources = ([explicit] if explicit is not None else []) + [
                    (module, spelling)
                    for module in owner.wildcards
                    if spelling not in owner.wildcard_exclusions.get(module, ())
                ]
                for module, remote in sources:
                    target = self.modules.get(module)
                    if target is None:
                        blocked = True
                    elif self._exported(target, remote):
                        child, invalid = yield target, remote
                        identities.update(child)
                        blocked |= invalid
                    elif explicit == (module, remote):
                        blocked = True
                # A USE-associated entity shadows a host-associated entity.
                # Consult the host only after proving no local entity exists.
                if not identities and not blocked and owner.parent is not None:
                    return (yield owner.parent, spelling)
                return identities, blocked

            key = (id(start), name)
            frames: list[
                tuple[
                    tuple[int, str],
                    Generator[tuple[Scope, str], _Lookup, _Lookup],
                ]
            ]
            active: set[tuple[int, str]]
            completed: dict[tuple[int, str], _Lookup]
            returned: _Lookup | None
            frames, active, completed, returned = (
                [(key, resolve(start, name))],
                {key},
                {},
                None,
            )
            while frames:
                current, frame = frames[-1]
                try:
                    owner, spelling = frame.send(returned)
                except StopIteration as done:
                    returned = completed[current] = done.value
                    active.remove(current)
                    frames.pop()
                    continue
                child = (id(owner), spelling)
                if child in active:
                    returned = set(), True
                elif child in completed:
                    returned = completed[child]
                else:
                    active.add(child)
                    frames.append((child, resolve(owner, spelling)))
                    returned = None
            identities, blocked = returned
            if blocked or len(identities) > 1:
                result = None, True
            else:
                identity = next(iter(identities), ())
                result = (
                    (
                        identity[3]
                        if identity and identity[0] == "intrinsic"
                        else None
                    ),
                    False,
                )
            # Save only the final root result. DFS subframes can depend on
            # active ancestors; sharing them would change cycle rejection.
            intrinsic_cache[lookup_key] = start, result
            return result

        def exports(
            module: str, visited: frozenset[str] = frozenset()
        ) -> set[str]:
            lookup_key = module, visited
            if lookup_key in export_cache:
                return export_cache[lookup_key]
            target = self.modules.get(module)
            if target is None or module in visited:
                return set()
            names = (
                set(target.bindings)
                | set(target.imports)
                | set(direct_kinds(target))
            )
            for parent in target.wildcards:
                names.update(exports(parent, visited | {module}))
            result = {name for name in names if self._exported(target, name)}
            # Cyclic/diamond export paths can have many distinct visited
            # sets. This is an optimization budget, never an analysis limit.
            if len(export_cache) < 4096:
                export_cache[lookup_key] = result
            return result

        for local, (module, remote) in scope.imports.items():
            imported.append((local, module, remote))
        for module in scope.wildcards:
            target = self.modules.get(module)
            if target:
                imported += [
                    (name, module, name) for name in sorted(exports(module))
                ]
        candidates = set(direct_kinds(scope)) | selectors(scope)
        for local, module, remote in [
            *((name, None, None) for name in sorted(candidates)),
            *imported,
        ]:
            if module is not None:
                target = self.modules.get(module)
                if target is None or not self._exported(target, remote):
                    continue
            # Resolve the complete local import set. Choosing one declaration
            # here would silently price/lower an ambiguous imported kind.
            intrinsic, conflict = intrinsic_export(scope, local)
            if conflict:
                if local not in scope.bindings:
                    scope.kinds.values[local] = None
                continue
            binding = root_binding(scope, local)
            if binding is None:
                if intrinsic is not None:
                    scope.kinds.values[local] = intrinsic
                continue
            if (
                binding.dtype != "integer"
                or binding.rank
                or "parameter" not in binding.attributes
            ):
                continue
            owner = self.modules.get(binding.root.split("::", 1)[0])
            if owner is None:
                continue
            self._import_kinds(owner, active, _lookups=lookups)
            try:
                value = owner.constant(binding.name)
            except CompilationError:
                continue
            if local not in scope.bindings:
                scope.kinds.values[local] = value

    def _specification(
        self,
        scope: Scope,
        arguments: Sequence[str] = (),
        qualified: str | None = None,
    ) -> list[str]:
        spec = part_of(scope.node, "Specification_Part")
        scope.kinds = _KindScope(
            spec, scope.parent.kinds if scope.parent else None
        )
        issues: list[str] = []
        for node in children_of(spec):
            name = kind_of(node)
            if name == "Use_Stmt":
                nature, _, module, only, symbols = node.items
                module = str(module).lower()
                if (
                    module
                    in {"ieee_arithmetic", "ieee_exceptions", "ieee_features"}
                    and str(nature).lower() != "non_intrinsic"
                    and (
                        str(nature).lower() == "intrinsic"
                        or module not in self.modules
                    )
                ):
                    # Standard intrinsic modules do not export mutable user
                    # storage which could shadow a host capture. Their calls
                    # still require explicit numerical/effect support below.
                    unrestricted = (
                        str(only).upper().replace(" ", "") != ",ONLY:"
                    )
                    if symbols is not None:
                        for item in symbols.items:
                            local, remote = (
                                (
                                    str(item.items[1]).lower(),
                                    str(item.items[2]).lower(),
                                )
                                if kind_of(item) == "Rename"
                                else (str(item).lower(), str(item).lower())
                            )
                            identity = "$intrinsic::" + module + "::" + remote
                            previous = scope.intrinsic_procedures.get(local)
                            if (
                                previous is not None
                                and previous != identity
                                and (
                                    _ieee_export(previous) is None
                                    or _ieee_export(previous)
                                    != _ieee_export(identity)
                                )
                            ):
                                scope.ambiguous_imports.add(local)
                            scope.intrinsic_procedures[local] = identity
                    if unrestricted:
                        scope.intrinsic_wildcards.add(module)
                    continue
                if (
                    module in _KindScope.intrinsic_kinds
                    and str(nature).lower() != "non_intrinsic"
                ):
                    continue
                unrestricted = str(only).upper().replace(" ", "") != ",ONLY:"
                renamed: set[str] = set()
                if symbols is not None:
                    for item in symbols.items:
                        local, remote = (
                            (str(item.items[1]), str(item.items[2]))
                            if kind_of(item) == "Rename"
                            else (str(item), str(item))
                        )
                        local, remote = local.lower(), remote.lower()
                        if kind_of(item) == "Rename":
                            renamed.add(remote)
                        previous = scope.imports.get(local)
                        if previous is not None and previous != (
                            module,
                            remote,
                        ):
                            # Do not arbitrarily choose between explicit local
                            # names. A later canonical-export merge can admit
                            # aliases that are proven to name the same entity.
                            scope.ambiguous_imports.add(local)
                        scope.imports[local] = module, remote
                if unrestricted:
                    if module in scope.wildcard_exclusions:
                        scope.wildcard_exclusions[module].intersection_update(
                            renamed
                        )
                    else:
                        scope.wildcards.append(module)
                        scope.wildcard_exclusions[module] = renamed
            elif name == "Interface_Block":
                start = required_part(node, "Interface_Stmt")
                abstract = start.items[0] == "ABSTRACT"
                generic = (
                    str(start.items[0]).lower()
                    if start.items[0] is not None and not abstract
                    else None
                )
                members: list[tuple[str, str]] = []
                for item in children_of(node):
                    if kind_of(item) == "Procedure_Stmt":
                        members += [
                            (scope.module, str(p).lower())
                            for p in item.items[0].items
                        ]
                if abstract and all(
                    kind_of(item)
                    in {
                        "Interface_Stmt",
                        "End_Interface_Stmt",
                        "Subroutine_Body",
                        "Function_Body",
                        "Comment",
                    }
                    for item in children_of(node)
                ):
                    # An abstract interface executes nothing and supplies no
                    # callable implementation. Keep its identifiers in the
                    # existing unresolved-procedure namespace: they shadow
                    # intrinsics/source targets, including through USE renames,
                    # without granting direct or dummy-procedure dispatch.
                    for item in children_of(node):
                        header = (
                            part_of(item, "Subroutine_Stmt")
                            if kind_of(item) == "Subroutine_Body"
                            else part_of(item, "Function_Stmt")
                            if kind_of(item) == "Function_Body"
                            else None
                        )
                        if header is not None:
                            scope.procedure_arguments.add(
                                str(header.items[1]).lower()
                            )
                elif generic and members:
                    # Separate original interface blocks contribute to one
                    # generic; later blocks must not hide earlier specifics.
                    scope.generics.setdefault(generic, []).extend(members)
                elif generic is None and all(
                    kind_of(item)
                    in {
                        "Interface_Stmt",
                        "End_Interface_Stmt",
                        "Subroutine_Body",
                        "Function_Body",
                        "Comment",
                    }
                    for item in children_of(node)
                ):
                    # An explicit external declaration executes nothing. Keep
                    # its names as external/shadowing bindings; each call still
                    # needs independent source/effect/interface authority. An
                    # unrelated opaque declaration must not poison the effects
                    # of numerical work elsewhere in this original routine.
                    for item in children_of(node):
                        header = (
                            part_of(item, "Subroutine_Stmt")
                            if kind_of(item) == "Subroutine_Body"
                            else part_of(item, "Function_Stmt")
                            if kind_of(item) == "Function_Body"
                            else None
                        )
                        if header is not None:
                            scope.externals.add(str(header.items[1]).lower())
                else:
                    issues.append("non-module generic interface is unavailable")
            elif name == "Procedure_Declaration_Stmt":
                interface, attributes, entities = node.items
                if (
                    kind_of(interface) == "Name"
                    and attributes is None
                    and all(
                        kind_of(item) == "Name"
                        for item in children_of(entities)
                    )
                ):
                    # Merely declaring an ordinary dummy procedure executes
                    # nothing. An invocation still needs its own resolved
                    # source target; never infer its effects from this type.
                    names = {
                        str(item).lower() for item in children_of(entities)
                    }
                    scope.procedure_arguments.update(
                        names.intersection(arguments)
                    )
                    scope.externals.update(names)
                else:
                    issues.append(
                        "procedure association or initialization requires source proof"
                    )
            elif name == "External_Stmt":
                names = {
                    str(item).lower() for item in children_of(node.items[-1])
                }
                scope.externals.update(names)
                scope.procedure_arguments.update(names.intersection(arguments))
            elif name == "Access_Stmt":
                mode, names = node.items
                public = str(mode).lower() == "public"
                if names is None:
                    scope.default_public = public
                else:
                    scope.access.update(
                        (str(item).lower(), public) for item in names.items
                    )
            elif name == "Type_Declaration_Stmt":
                dtype, attrs, entities = node.items
                if kind_of(dtype) == "Intrinsic_Type_Spec":
                    try:
                        base, width = declared_type(
                            dtype, scope.kinds, SourceLocation(str(scope.path))
                        )
                    except CompilationError:
                        base, width = str(dtype.items[0]).lower(), None
                else:
                    base, width = str(dtype).lower(), None
                attrs = tuple(children_of(attrs))
                flags = frozenset(str(a).split("(")[0].lower() for a in attrs)
                dimension = next(
                    (
                        a.items[1]
                        for a in attrs
                        if kind_of(a) == "Dimension_Attr_Spec"
                    ),
                    None,
                )
                intent = next(
                    (
                        str(a.items[1]).lower()
                        for a in attrs
                        if kind_of(a) == "Intent_Attr_Spec"
                    ),
                    None,
                )
                for entity in entities.items:
                    variable, shape, _, initializer = entity.items
                    variable = str(variable).lower()
                    shape = shape if shape is not None else dimension
                    dimensions = (
                        tuple(children_of(shape.items[0])) + (shape,)
                        if shape is not None
                        and kind_of(shape) == "Assumed_Size_Spec"
                        else tuple(children_of(shape))
                    )
                    lower_nodes = tuple(
                        d.items[1]
                        if kind_of(d) == "Assumed_Size_Spec"
                        else d.items[0]
                        for d in dimensions
                    )
                    lowers = tuple(
                        str(lower) if lower is not None else "1"
                        for lower in lower_nodes
                    )
                    persistent = "save" in flags or (
                        initializer is not None and "parameter" not in flags
                    )
                    attributes = flags | (
                        {"save"} if persistent else set[str]()
                    )
                    root = (
                        f"argument::{variable}"
                        if variable in arguments
                        else f"{qualified}::{variable}"
                        if qualified
                        else f"{scope.module}::{variable}"
                    )
                    binding = Binding(
                        variable,
                        root,
                        base,
                        width,
                        len(dimensions),
                        intent,
                        frozenset(attributes),
                        lowers,
                        lower_nodes,
                        dimensions,
                        declaring_scope=scope,
                    )
                    scope.bindings[variable] = binding
                    if (
                        kind_of(dtype) == "Intrinsic_Type_Spec"
                        and dtype.items[1] is not None
                    ):
                        self.kind_expressions.append(
                            (binding, scope, dtype.items[1].items[1])
                        )
            elif name not in {
                "Implicit_Part",
                "Comment",
                "Public_Stmt",
                "Private_Stmt",
                "Access_Stmt",
                "Derived_Type_Def",
            }:
                issues.append(f"specification effect unavailable: {name}")
        from compiler.frontend.component_bindings import register_types

        register_types(self, scope, spec)
        return issues

    def _exported(self, scope: Scope, name: str) -> bool:
        name = name.lower()
        if name in scope.access:
            return scope.access[name]
        binding = scope.bindings.get(name)
        if binding and "private" in binding.attributes:
            return False
        if binding and "public" in binding.attributes:
            return True
        return scope.default_public

    def use_sources(
        self, scope: Scope, name: str
    ) -> tuple[tuple[str, str], ...] | None:
        """Visible USE candidates, including exclusions on unrestricted renames.

        Repeated unrestricted imports intersect exclusions: another USE can
        make the original name visible again. Explicit ONLY imports remain
        available independently of those exclusions.
        """
        if name in scope.ambiguous_imports:
            return None
        choices = [scope.imports[name]] if name in scope.imports else []
        choices += [
            (module, name)
            for module in scope.wildcards
            if name not in scope.wildcard_exclusions.get(module, ())
        ]
        return tuple(dict.fromkeys(choices))

    def _binding(
        self,
        scope: Scope,
        name: Base | str,
        visited: frozenset[tuple[str, int, str]] = frozenset(),
    ) -> Binding | None:
        if kind_of(name) == "Data_Ref":
            from compiler.frontend.component_bindings import resolve_binding

            return resolve_binding(self, scope, name)
        name = str(name).lower()
        key = (scope.module, id(scope), name)
        if key in visited or name in scope.hidden:
            return None
        if name in scope.bindings:
            return scope.bindings[name]
        if name in scope.intrinsic_procedures or (
            name.startswith("ieee_") and scope.intrinsic_wildcards
        ):
            return None
        found: list[Binding] = []
        sources = self.use_sources(scope, name)
        if sources is None:
            return None
        for module, remote in sources:
            if module in self.modules:
                if not self._exported(self.modules[module], remote):
                    if name in scope.imports and scope.imports[name] == (
                        module,
                        remote,
                    ):
                        return None
                    continue
                binding = self._binding(
                    self.modules[module], remote, visited | {key}
                )
                if binding:
                    found.append(binding)
            else:
                return None  # A local USE name shadows any parent binding.
        roots = {b.root: b for b in found}
        if roots:
            return next(iter(roots.values())) if len(roots) == 1 else None
        return (
            self._binding(scope.parent, name, visited | {key})
            if scope.parent
            else None
        )

    def _candidates(
        self,
        scope: Scope,
        name: Base | str,
        visited: frozenset[tuple[str, int, str]] = frozenset(),
    ) -> list[str]:
        name = str(name).lower()
        key = (scope.module, id(scope), name)
        if key in visited:
            return []
        if name in scope.bindings or name in scope.hidden:
            return []
        if name in scope.procedure_arguments:
            # Propagate a noncallable/unresolved declaration through USE and
            # reexports. An empty result would permit a caller to fall back to
            # a same-spelling host or external implementation accidentally.
            return [
                "$unresolved_procedure::"
                + getattr(scope, "qualified", scope.module)
                + "::"
                + name
            ]
        if name in scope.intrinsic_procedures:
            return [scope.intrinsic_procedures[name]]
        if name.startswith("ieee_") and scope.intrinsic_wildcards:
            return [
                "$intrinsic::"
                + sorted(scope.intrinsic_wildcards)[0]
                + "::"
                + name
            ]
        if name in scope.procedures:
            return [scope.procedures[name]]
        external = "$external::" + name
        if name in scope.externals:
            return (
                [external]
                if external in self.routines or external in self.functions
                else []
            )
        if name in scope.generics:
            return [m + "::" + p for m, p in scope.generics[name]]
        sources = self.use_sources(scope, name)
        if sources is None:
            return []
        own = scope.module + "::" + name
        if (
            scope.parent is None
            and scope.module in self.modules
            and (own in self.routines or own in self.functions)
        ):
            return [own]
        found: list[str] = []
        for module, remote in sources:
            if module not in self.modules:
                if module in scope.wildcards:
                    return []
                found.append(module + "::" + remote)
                continue
            if not self._exported(self.modules[module], remote):
                if name in scope.imports and scope.imports[name] == (
                    module,
                    remote,
                ):
                    return []
                continue
            found += self._candidates(
                self.modules[module], remote, visited | {key}
            )
        if found:
            return sorted(set(found))
        if scope.parent is not None:
            return self._candidates(scope.parent, name, visited | {key})
        return (
            [external]
            if external in self.routines or external in self.functions
            else []
        )

    def resource_identity_boundary(self, binding: Binding) -> str | None:
        """Reserved formal roots cannot also identify defining module storage."""
        module = self.modules.get("argument")
        if module is not None and any(
            binding is value for value in module.bindings.values()
        ):
            return (
                "source module name argument collides with canonical dummy resources: "
                + binding.root
            )
        return None

    def _unknown_exports(self, scope: Scope | None) -> bool:
        # An unavailable wildcard USE can supply a procedure with the same
        # spelling as an intrinsic. A known local argument says nothing about
        # which implementation of SUM/SIZE/etc. was invoked.
        while scope is not None:
            if any(module not in self.modules for module in scope.wildcards):
                return True
            scope = scope.parent
        return False

    @staticmethod
    def _literal_signature(
        scope: Scope, node: Base
    ) -> tuple[str, int | None, int]:
        """The type, kind and rank of a literal constant; the kind is None where it cannot be evaluated."""
        dtype = {
            "Int_Literal_Constant": "integer",
            "Real_Literal_Constant": "real",
            "Logical_Literal_Constant": "logical",
        }[kind_of(node)]
        width = 8 if dtype == "real" and "d" in node.items[0].lower() else 4
        if node.items[1] is not None:
            try:
                width = scope.constant(node.items[1])
            except CompilationError:
                width = None
        return dtype, width, 0

    @overload
    def source_scope_for(self, node: Base, default: Scope) -> Scope: ...
    @overload
    def source_scope_for(
        self, node: Base, default: None = None
    ) -> Scope | None: ...
    def source_scope_for(
        self, node: Base, default: Scope | None = None
    ) -> Scope | None:
        from compiler.frontend.component_bindings import source_scope_for

        return source_scope_for(self, node, default)
