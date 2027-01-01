"""
Bounded source effects of each **Routine** of the sources, independent of
numerical lowering.

The resident export builds this analysis to select and export **Entries**. It
binds the variables and components of the routines that the export looks at and
resolves the routines that their calls reach. It also bounds what native calls
may access, for the **Entries** and for the **Host access** of native
statements.

This analysis never executes bounds or rewrites original calls. Its sections are
conservative whole resources; logical array subscripts are retained as evidence,
not mistaken for physical transfer coordinates. Unknown effects are boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from importlib.resources import files
from itertools import takewhile
from pathlib import Path
from typing import Any, NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import Refusal, find_refusals
from compiler.frontend.kinds import KindScope
from compiler.frontend.openmp import list_directives
from compiler.frontend.resolver import (
    NAMING_CONSTRUCTS,
    UNKNOWN,
    Declared,
    Resolver,
    Unknown,
    find_implicit_types,
    read_scope_names,
)
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.syntax import (
    AttributeStatements,
    find_dimension,
    find_entity_initializer,
    find_entity_shape,
    find_header,
    find_lower_bound,
    find_parent_past,
    find_part,
    find_result_type_spec,
    get_intrinsic_type_spec,
    get_module_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_children,
    list_dummy_argument_names,
    list_shape_axes,
    list_written_in,
    parse_fortran,
    read_attribute_statements,
    read_entity_name,
    read_intent,
    require_header,
    require_part,
)
from compiler.frontend.uses import (
    read_use_statement,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.kinds import DEFAULT_KIND
from compiler.source_analysis.call_model import CallModel, read_call_model
from compiler.source_analysis.callees import Callees
from compiler.source_analysis.component_bindings import (
    find_source_scope,
    register_associates,
    register_types,
    resolve_binding,
)
from compiler.source_analysis.names import Modules, VisibleNames
from compiler.source_analysis.routines import map_modules
from compiler.source_analysis.source_scopes import (
    Binding,
    BindingRecord,
    ComponentSchema,
    PartRecord,
    Routine,
    Scope,
)

__all__ = [
    "Binding",
    "BindingRecord",
    "PartRecord",
    "Routine",
    "Scope",
    "SourceEffects",
]


def _attach_execution_directives(node: Base) -> None:
    """
    Recover original executable prefixes that fparser stores in specs.

    For

        subroutine s(a, n)
            real :: a(n)
            !$omp parallel
            !$omp do
            do i = 1, n

    fparser ends the specification part with the two comments. They become
    the first nodes of the execution part.

    Move the existing comment nodes, never manufactured spans or directives.
    Only a trailing comment suffix beginning a parallel region qualifies;
    declaration directives and comments separated by declarations stay put.
    All source identities are captured after this parser normalization.
    """
    specification, execution = (
        find_part(node, "Specification_Part"),
        find_part(node, "Execution_Part"),
    )

    def detach_prefixes(parent: Base) -> None:
        if not hasattr(parent, "content"):
            return

        children: list[Base] = []
        for child in parent.content:
            # Own statement list: the constructs into which fparser puts the
            # comments before them.
            if kind_of(child) in {
                "Block_Nonlabel_Do_Construct",
                "Block_Label_Do_Construct",
                "If_Construct",
                "Associate_Construct",
                "Case_Construct",
            }:
                while child.content and kind_of(child.content[0]) == "Comment":
                    children.append(child.content.pop(0))
            detach_prefixes(child)
            children.append(child)
        parent.content[:] = children

    # A previous team's join must not become part of a following loop merely
    # because fparser attached its leading comments there.
    # Preserve the actual comment objects and their order before recording
    # original-source roles.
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

    opening = next(list_directives([str(item) for item in trailing]), None)
    if opening is None or not re.match(r"(?i)parallel(?:\s|$)", opening.text):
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


# What stands for the module in the identity of a routine without one, and of a
# main program.
_EXTERNAL = "$external"
_PROGRAM = "$program"

# What stands for the module in the resource of a dummy argument.
_ARGUMENT = "argument"

# The intrinsic routines that read the IEEE exception flags.
_IEEE_OBSERVERS = ("ieee_get_flag", "ieee_get_status")

# The parts of an interface block that declares routines without implementing or
# naming any.
_INTERFACE_BODIES = frozenset(
    {
        "Interface_Stmt",
        "End_Interface_Stmt",
        "Subroutine_Body",
        "Function_Body",
        "Comment",
    }
)

# How deep lookups through USE and host association, and helper calls, may nest.
_DEPTH = 8


def _read_declared_type(spec: Base, scope: Scope) -> tuple[str, int | None]:
    """
    Read the type and kind an ``Intrinsic_Type_Spec`` declares in a scope.

    For ``real(8)`` they are ``("real", 8)``. The kind is None where the
    sources do not show it: such a declaration selects no generic specific.
    """
    try:
        return get_intrinsic_type_spec(
            spec, scope.kinds, SourceLocation(FileLine(str(scope.path)), ())
        )
    except CompilationError:
        return str(spec.items[0]).lower(), None


def _is_known_interface(block: Base) -> bool:
    """
    Tell whether an interface block only names routines or gives their
    interfaces. It executes nothing then.
    """
    spec, *_ = require_part(block, "Interface_Stmt").items
    bodies_only = all(
        kind_of(item) in _INTERFACE_BODIES for item in list_children(block)
    )
    if spec is None or spec == "ABSTRACT":
        return bodies_only
    return any(
        kind_of(item) == "Procedure_Stmt" for item in list_children(block)
    )


def _only_names_routines(declaration: Base) -> bool:
    """
    Tell whether a PROCEDURE declaration only names routines, each without an
    attribute or an initial target. It executes nothing then.
    """
    interface, attributes, entities = declaration.items
    return (
        kind_of(interface) == "Name"
        and attributes is None
        and all(kind_of(item) == "Name" for item in list_children(entities))
    )


# The module by which direct device clients use the runtime.
_RUNTIME_MODULE = "fort_scoped_memory"


def _read_runtime_interface() -> str:
    """Read the source of ``_RUNTIME_MODULE``."""
    return files("compiler.runtime").joinpath("scoped_memory.f90").read_text()


class _KnownTypes(NamedTuple):
    """Finds the derived types whose definitions the sources show."""

    analysis: SourceEffects

    def resolve(self, scope: Scope, name: str) -> ComponentSchema | None:
        """Find a type, None where the sources do not show one."""
        found = self.analysis.find_type(scope, name)
        return found if isinstance(found, ComponentSchema) else None


class SourceEffects:
    # Set by a consumer: whether a fixed scalar field of an element of a native
    # array is native metadata (``find_component_access``).
    _native_metadata = False

    def __init__(
        self,
        paths: Iterable[Path],
        *,
        program_roots: tuple[str, ...] = (),
        shares_trees: bool = False,
        outside_code: Sequence[str] = (),
    ):
        """
        Analyse the sources at ``paths``.

        ``program_roots`` names the main programs (``$program::name``) whose
        bodies are analysed as routines.

        With ``shares_trees``, the passes can read the trees afterwards without
        parsing the sources again. Directives then stay where fparser puts them
        (see ``_attach_execution_directives``).

        ``outside_code`` are the names and patterns that the description gives
        **Outside code** (see ``call_model``).
        """
        self._outside_code = tuple(outside_code)
        self._shares_trees = shares_trees
        self.depth_limit, self.routine_limit = _DEPTH, 1
        self.modules: dict[str, Scope]
        self.routines: dict[str, Routine]
        self.modules, self.routines = {}, {}
        self.functions: set[str] = set()
        self.numerical_helpers: dict[str, Routine] = {}

        # The first form of each routine that is not accepted (see
        # ``accepted_forms``).
        # Nothing but the declarations of such a routine is relied on.
        self.refused: dict[str, Refusal] = {}
        self._refusals: dict[int, Refusal] = {}

        # Generic specs of defined assignment, including imports and bindings.
        self.assignment_specs: list[Base] = []

        # Identities of derived type definitions with an assignment binding.
        self.assignment_owners: set[int] = set()

        # What the modules of the sources declare, and which scope gives a name
        # its meaning.
        # A module that no source holds may bring any name here, and hide a
        # variable of the sources.
        self.model = Modules(Resolver(self._find_module_node))
        self.resolver = self.model.resolver
        self.derived_types = _KnownTypes(self)

        # The scopes of the routines and of the constructs that give names a
        # meaning of their own, by the identity of their nodes.
        self.scopes_by_node: dict[int, Scope] = {}

        inputs = SourceInputs(paths)
        self.sources = inputs.sources

        # Construct scopes belong to individual nodes.
        # The resident resolver must read the same trees as the export.
        self.texts = tuple(inputs.texts.values())
        self.trees: list[Base] = []

        # What the parts of each routine do, by its qualified name (see
        # ``scopes.liveness.PartEffects``).
        self.part_effects: dict[str, Any] = {}

        # The modules of the runtime that the sources use without holding them.
        self._runtime_modules: dict[str, Base] = {}

        if any(
            not name.startswith(_PROGRAM + "::")
            or not re.fullmatch(
                r"[a-z][a-z0-9_]*", name.removeprefix(_PROGRAM + "::")
            )
            for name in program_roots
        ):
            raise CompilationError(
                "program metadata requires exact named original program roots"
            )

        external_nodes, program_nodes = self._read(inputs, program_roots)
        for scope in self.modules.values():
            scope.issues = self._read_specification(scope)
            if scope.module == _ARGUMENT:
                scope.issues.append(
                    "source module name argument collides with canonical dummy resources"
                )

        for scope in self.modules.values():
            for node in list_written_in(scope.node):
                self._register_routine(scope, node)

        for filename, node in external_nodes:
            self._register_routine(
                Scope(_EXTERNAL, filename, node), node, source_kind="external"
            )

        for filename, node in program_nodes:
            self._register_program(filename, node)

        for routine in self.numerical_helpers.values():
            register_associates(self, routine)

    @cached_property
    def call_model(self) -> CallModel:
        """
        What names mean in the sources, and which routines calls run.

        A module that no source holds brings only the names that the
        description gives **Outside code** (see ``Resolver.__init__``).
        """
        if not self._runtime_modules:
            return read_call_model(
                self.texts, self.trees, self._outside_code, self.resolver
            )

        interface = _read_runtime_interface()
        return read_call_model(
            (*self.texts, interface),
            [*self.trees, parse_fortran(interface)],
            self._outside_code,
            self.resolver,
        )

    def _find_module_node(self, module: str) -> Base | None:
        """Find a module of the sources, or of the runtime that they use."""
        scope = self.modules.get(module)
        return (
            self._runtime_modules.get(module) if scope is None else scope.node
        )

    def look_in(self, scope: Scope) -> VisibleNames:
        """Look up names as a scope sees them."""
        nodes = list(scope.list_nodes())
        constructs = tuple(
            takewhile(lambda node: kind_of(node) in NAMING_CONSTRUCTS, nodes)
        )
        while kind_of(scope.node) in NAMING_CONSTRUCTS:
            assert scope.parent is not None
            scope = scope.parent
        return VisibleNames(
            tuple(nodes[len(constructs) :]),
            getattr(scope, "qualified", scope.module),
            self.call_model.modules,
            constructs,
        )

    def resolve_routine(self, scope: Scope, name: Base | str) -> Callees | None:
        """
        Resolve a name in a scope as that of a routine, None where it is no
        routine's (see ``callees.resolve_name_in``).
        """
        return self.call_model.resolve_routine(
            str(name).lower(), self.look_in(scope)
        )

    def has_meaning(self, scope: Scope, name: str) -> bool:
        """
        Tell whether a lower-case name may mean something else in a scope than
        the intrinsic routine of that name.
        """
        return (
            self.look_in(scope).find_meaning(name) is not None
            or self.resolve_routine(scope, name) is not None
        )

    def _read(
        self, inputs: SourceInputs, program_roots: tuple[str, ...]
    ) -> tuple[list[tuple[Path, Base]], list[tuple[Path, Base]]]:
        """
        Parse the sources and register their modules.

        Returns the subroutines of no module and the main programs asked for,
        each with its file. External functions are known by name and binding
        label only.
        """
        external_nodes: list[tuple[Path, Base]] = []
        program_nodes: list[tuple[Path, Base]] = []
        source_nodes = 0
        used: set[str] = set()
        for filename in inputs.paths:
            tree = inputs.parse(filename, shared=self._shares_trees)
            self.trees.append(tree)
            self._refusals.update(find_refusals(tree).routines)
            for node in list_children(tree):
                if (
                    kind_of(node) == "Main_Program"
                    and (statement := find_part(node, "Program_Stmt"))
                    is not None
                    and f"{_PROGRAM}::{str(statement.items[1]).lower()}"
                    in program_roots
                ):
                    program_nodes.append((filename, node))
                elif kind_of(node) == "Subroutine_Subprogram":
                    external_nodes.append((filename, node))
                elif kind_of(node) == "Function_Subprogram":
                    name = (
                        f"{_EXTERNAL}::"
                        f"{get_routine_name(require_part(node, 'Function_Stmt'))}"
                    )
                    if name in self.functions:
                        raise CompilationError(
                            "duplicate external source routine " + name
                        )

                    self.functions.add(name)
                    self._note_refusal(name, node)

            for node in walk(tree):
                source_nodes += isinstance(node, Base)
                if (
                    kind_of(node) == "Generic_Spec"
                    and str(node).lower() == "assignment(=)"
                ):
                    self.assignment_specs.append(node)
                    owner = find_parent_past(
                        node, {"Generic_Binding", "Type_Bound_Procedure_Part"}
                    )
                    if (
                        owner is not None
                        and kind_of(owner) == "Derived_Type_Def"
                    ):
                        self.assignment_owners.add(id(owner))

                if kind_of(node) == "Use_Stmt":
                    used.add(read_use_statement(node).module)
                if kind_of(node) != "Module":
                    continue

                module = get_module_name(node)
                if module in self.modules:
                    raise CompilationError(f"duplicate source module {module}")

                self.modules[module] = Scope(module, filename, node)

        # Direct device clients import the runtime's types and C interfaces.
        # An erroneous publication here would invalidate live device handles.
        if _RUNTIME_MODULE in used - self.modules.keys():
            self._runtime_modules = map_modules(
                [parse_fortran(_read_runtime_interface())]
            )

        # One bound for the routines and declarations a lookup may pass: the
        # size of the sources.
        self.routine_limit = max(1, source_nodes)
        return external_nodes, program_nodes

    def _note_refusal(self, qualified: str, node: Base) -> None:
        """Note a routine that has a form that is not accepted."""
        refusal = self._refusals.get(id(node))
        if refusal is not None:
            self.refused[qualified] = refusal

    def _register_routine(
        self, parent: Scope, node: Base, *, source_kind: str = "module"
    ) -> None:
        """
        Register a subroutine or a function of a module, of a routine or of no
        module, and what it contains.

        ``source_kind`` says which of these a subroutine is; a function says it
        for itself.
        """
        if not self._shares_trees:
            _attach_execution_directives(node)
        function = kind_of(node) == "Function_Subprogram"
        stmt = require_header(node)
        name = get_routine_name(stmt)
        qualified = getattr(parent, "qualified", parent.module) + "::" + name
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError("duplicate source routine " + qualified)

        child = Scope(
            parent.module,
            parent.path,
            node,
            parent if source_kind != "external" else None,
        )
        child.qualified = qualified
        self.scopes_by_node[id(node)] = child
        self._note_refusal(qualified, node)
        arguments = tuple(list_dummy_argument_names(stmt))
        issues = parent.issues + self._read_specification(
            child, arguments, qualified
        )

        # Its internal routines see what it declares: what is wrong with that is
        # wrong for them.
        child.issues = list(issues)

        if function:
            self.functions.add(qualified)
            self._declare_result(child, stmt)
            source_kind = "internal_function" if parent.parent else "function"

        routine = Routine(
            child,
            arguments,
            find_part(node, "Execution_Part"),
            qualified,
            issues,
            source_kind,
        )
        if not function:
            self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(child, node)

    def _declare_result(self, scope: Scope, stmt: Base) -> None:
        """
        Declare the result of a function whose type its FUNCTION statement
        gives.

        For ``real(8) function norm(x)`` it is the variable ``norm``, a REAL
        of kind 8. A function whose statement gives no type, or whose scope
        declares the result itself, gets nothing here.
        """
        prefix_type = find_result_type_spec(stmt)
        result = get_result_name(stmt)
        if (
            prefix_type is None
            or kind_of(prefix_type) != "Intrinsic_Type_Spec"
            or result in scope.bindings
        ):
            return

        base, width = _read_declared_type(prefix_type, scope)
        scope.bindings[result] = Binding(
            result,
            scope.qualified + "::" + result,
            base,
            width,
            0,
            declaring_scope=scope,
        )

    def _register_program(self, filename: Path, node: Base) -> None:
        """
        Retain an original named main frame for metadata and call ownership.
        """
        statement = find_part(node, "Program_Stmt")
        ending = find_part(node, "End_Program_Stmt")

        # Optional ownership metadata must not reject an unrelated legal main
        # frame that this first named-program slice cannot authenticate.
        if statement is None or ending is None:
            return

        name = str(statement.items[1]).lower()
        if ending.items[1] is not None and str(ending.items[1]).lower() != name:
            return

        if not self._shares_trees:
            _attach_execution_directives(node)
        qualified = f"{_PROGRAM}::{name}"
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError(
                "duplicate original program source " + qualified
            )

        scope = Scope(_PROGRAM, filename, node)
        scope.qualified = qualified
        self.scopes_by_node[id(node)] = scope
        self._note_refusal(qualified, node)
        issues = self._read_specification(scope, (), qualified)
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
            find_part(node, "Execution_Part"),
            qualified,
            issues,
            "program",
        )
        self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(scope, node)

    def _register_internal(self, parent: Scope, node: Base) -> None:
        for child in list_written_in(node):
            self._register_routine(parent, child, source_kind="internal")

    @cached_property
    def exception_observers(self) -> tuple[str, ...]:
        """
        Who calls the intrinsic routines that read the IEEE exception flags,
        as ``<routine> calls <name>``.

        Device arithmetic does not publish the CPU exception flags. Until that
        effect can be represented, even an observer in another configured caller
        conservatively prevents admission of new numerical closures. A user
        routine with the same spelling is not an intrinsic observer.
        """
        # A name that may mean one counts, also beside a meaning that the
        # sources do not show.
        resolver = self.resolver.copy_with_lookup_rules(skips_unknown=True)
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

                name = str(node.items[0]).lower()
                origins = resolver.find_origins(
                    find_source_scope(self, node, routine.scope).list_nodes(),
                    name,
                )
                observers += [
                    f"{qualified} calls $intrinsic::ieee_exceptions::{observer}"
                    for observer in _IEEE_OBSERVERS
                    if origins and observer in origins.intrinsic
                ]
        return tuple(sorted(set(observers)))

    def _read_specification(
        self,
        scope: Scope,
        arguments: Sequence[str] = (),
        qualified: str | None = None,
    ) -> list[str]:
        """
        Read the declarations of a scope's specification part into the scope.

        Returns what of it is not understood, as issues. ``arguments`` are the
        names of the dummy arguments of the scope's routine, and ``qualified``
        is the identity of the routine or construct, None for a module.
        """
        spec = find_part(scope.node, "Specification_Part")
        scope.kinds = (
            scope.parent.kinds.enter(scope.node)
            if scope.parent
            else KindScope(self.model.constants, (scope.node,))
        )
        attributes = read_attribute_statements(spec)
        issues: list[str] = []
        for node in list_children(spec):
            name = kind_of(node)
            if name == "Interface_Block":
                if not _is_known_interface(node):
                    issues.append("non-module generic interface is unavailable")
            elif name == "Procedure_Declaration_Stmt":
                if not _only_names_routines(node):
                    issues.append(
                        "procedure association or initialization requires source proof"
                    )
            elif name == "Type_Declaration_Stmt":
                self._declare(scope, node, arguments, qualified, attributes)
            elif name not in attributes.names_by_kind and name not in {
                "Access_Stmt",
                "Implicit_Part",
                "Comment",
                "Derived_Type_Def",
                "External_Stmt",
                "Use_Stmt",
            }:
                issues.append(f"specification effect unavailable: {name}")

        # Attributes may precede the type declaration.
        # An unsupported attribute on host-only data does not prevent
        # other Nests from becoming Entries.
        for kind in attributes.names_by_kind:
            if kind != "Contiguous_Stmt":
                issues.append(f"specification effect unavailable: {kind}")

        untyped = attributes.shapes.keys() - scope.bindings.keys()
        if untyped:
            implicit = find_implicit_types(scope.node)
            header = find_header(scope.node)
            result_type = find_result_type_spec(header) if header else None
            for variable in sorted(untyped):
                owner = scope
                if (
                    header
                    and result_type
                    and variable == get_result_name(header)
                ):
                    dtype = result_type
                elif given := implicit.get(variable[0]):
                    dtype = given.spec
                    # A contained Routine can shadow a host's kind name.
                    while (
                        given.scope is not None
                        and owner.node is not given.scope
                        and owner.parent
                    ):
                        owner = owner.parent
                else:
                    continue
                self._bind_variable(
                    scope,
                    variable,
                    arguments,
                    qualified,
                    attributes,
                    dtype,
                    owner=owner,
                )

        register_types(scope, spec)
        return issues

    def _declare(
        self,
        scope: Scope,
        node: Base,
        arguments: Sequence[str],
        qualified: str | None,
        separate: AttributeStatements,
    ) -> None:
        """
        Bind the entities of a type declaration statement in a scope.

        The resource of a variable is ``argument::name`` for a dummy argument,
        one of the names in ``arguments``. For any other variable it is
        ``qualified::name``, or ``module::name`` where ``qualified`` is None.
        """
        dtype, attrs, entities = node.items
        attrs = tuple(list_children(attrs))
        flags = frozenset(str(a).split("(")[0].lower() for a in attrs)
        dimension = find_dimension(attrs)
        intent = next(
            (read_intent(a) for a in attrs if kind_of(a) == "Intent_Attr_Spec"),
            None,
        )
        for entity in entities.items:
            variable = read_entity_name(entity)
            initializer = find_entity_initializer(entity)
            shape = find_entity_shape(entity, dimension)
            if kind_of(shape) == "Assumed_Rank_Spec":
                # The routine is refused, so nothing binds its dummy argument.
                continue

            attributes = flags
            if initializer is not None and "parameter" not in flags:
                attributes |= {"save"}
            self._bind_variable(
                scope,
                variable,
                arguments,
                qualified,
                separate,
                dtype,
                owner=scope,
                shape=shape,
                intent=intent,
                attributes=attributes,
            )

    def _bind_variable(
        self,
        scope: Scope,
        variable: str,
        arguments: Sequence[str],
        qualified: str | None,
        separate: AttributeStatements,
        dtype: Base | str,
        *,
        owner: Scope,
        shape: Base | None = None,
        intent: str | None = None,
        attributes: frozenset[str] = frozenset(),
    ) -> None:
        """Bind one variable in its own scope, resolving its type in owner."""
        if isinstance(dtype, str):
            base, width = dtype.lower(), DEFAULT_KIND
        elif kind_of(dtype) == "Intrinsic_Type_Spec":
            base, width = _read_declared_type(dtype, owner)
        else:
            base, width = str(dtype).lower(), None
        dimensions = list_shape_axes(separate.shapes.get(variable, shape))
        lower_nodes = tuple(find_lower_bound(axis) for axis in dimensions)
        lowers = tuple(
            str(lower) if lower is not None else "1" for lower in lower_nodes
        )
        root = (
            f"{_ARGUMENT}::{variable}"
            if variable in arguments
            else f"{qualified}::{variable}"
            if qualified
            else f"{scope.module}::{variable}"
        )
        scope.bindings[variable] = Binding(
            variable,
            root,
            base,
            width,
            len(dimensions),
            separate.intents.get(variable, intent),
            attributes | separate.get_flags(variable),
            lowers,
            lower_nodes,
            dimensions,
            declaring_scope=scope,
        )

    def _find_binding(self, scope: Scope, name: Base | str) -> Binding | None:
        """
        Find the variable that a name or a component reference means in a scope.

        Returns None where it means no variable that can be followed.
        """
        if isinstance(name, Base) and kind_of(name) == "Data_Ref":
            return resolve_binding(self, scope, name)
        found = self.find_variable(scope, name)
        return found if isinstance(found, Binding) else None

    def find_known_variable(
        self, scope: Scope, name: Base | str
    ) -> Binding | None:
        """
        Find the variable that a name or a component reference means in a
        scope, None where it means none.

        Raises ``CompilationError`` where it may be one (see
        ``find_variable``). That keeps a nest that names it on the host.
        """
        if isinstance(name, Base) and kind_of(name) == "Data_Ref":
            return resolve_binding(self, scope, name)

        found = self.find_variable(scope, str(name).lower())
        if isinstance(found, Unknown):
            raise CompilationError(f"the sources do not show what {name} means")
        return found

    def find_variable(
        self, scope: Scope, name: Base | str
    ) -> Binding | Unknown | None:
        """
        Find the variable that a name means in a scope.

        Returns None where it means none: no scope names it, or the one that
        does makes it a routine, a type or a name of an intrinsic module.
        Returns UNKNOWN where it may be a
        variable: the sources do not show what the name means, no type
        declaration declares it, or it is an associate name of what FTC does not
        follow.
        """
        name = str(name).lower()
        for holder in scope.list_scopes():
            # The exporter gives a routine's scope names of its own for a while.
            binding = holder.bindings.get(name)
            if binding is not None:
                return binding

            found = self.resolver.find_in_scope(holder.node, name)
            if isinstance(found, Declared):
                return self._read_variable(found)
            if found is not None:
                origins = self.resolver.find_origins((holder.node,), name)
                return None if origins and origins.is_intrinsic() else found
        return None

    def list_possible_variables(
        self, scope: Scope, name: Base | str
    ) -> list[Binding]:
        """
        List the variables that a name may mean in a scope.

        It is the one that ``find_variable`` finds. Where the sources do not
        show what the name means, it is each variable that a scope around gives
        the name.
        """
        found = self.find_variable(scope, name)
        if isinstance(found, Binding):
            return [found]
        if found is None:
            return []

        name = str(name).lower()
        return [
            variable
            for holder in scope.list_scopes()
            if (origins := self.resolver.find_origins((holder.node,), name))
            for declared in origins.declared
            if isinstance(variable := self._read_variable(declared), Binding)
        ] + [
            holder.bindings[name]
            for holder in scope.list_scopes()
            if name in holder.bindings
        ]

    def find_type(
        self, scope: Scope, name: str
    ) -> ComponentSchema | Unknown | None:
        """
        Find the derived type that a lower-case name means in a scope.

        Returns None where no scope names it, and UNKNOWN where the sources do
        not show its definition.
        """
        found = self.resolver.find_meaning(
            scope.list_nodes(), name, type_name=True
        )
        if not isinstance(found, Declared):
            return found

        defining = (
            self.modules.get(found.module)
            if found.module is not None
            else next(
                holder
                for holder in scope.list_scopes()
                if holder.node is found.node
            )
        )
        return (
            UNKNOWN
            if defining is None
            else defining.component_types.get(found.name, UNKNOWN)
        )

    def _read_variable(self, found: Declared) -> Binding | Unknown | None:
        """Read the variable that the resolver found declared."""
        module = self.modules.get(found.module or "")
        if module is not None and found.name in module.bindings:
            return module.bindings[found.name]

        named = read_scope_names(self.resolver.find_declaring_node(found))
        return (
            None if found.name in named.not_variables | named.types else UNKNOWN
        )

    def find_resource_identity_boundary(self, binding: Binding) -> str | None:
        """
        Find why the resource of a binding does not identify its storage.

        The resources of dummy arguments begin with ``argument::``, and so do
        those of the variables of a module named ``argument``: such a variable
        gets the reason. Returns None for any other binding.
        """
        module = self.modules.get(_ARGUMENT)
        if module is not None and any(
            binding is value for value in module.bindings.values()
        ):
            return (
                "source module name argument collides with canonical dummy resources: "
                + binding.root
            )
        return None

    def _has_unknown_exports(self, scope: Scope | None) -> bool:
        # A USE statement or an INCLUDE line may bring a routine of an
        # intrinsic's name that the sources do not show.
        # A known local argument says nothing about which implementation of
        # SUM/SIZE/etc. was invoked.
        while scope is not None:
            names = read_scope_names(scope.node)
            if names.includes or self.resolver.may_bring_unknown_names(
                names.imports
            ):
                return True
            scope = scope.parent
        return False
