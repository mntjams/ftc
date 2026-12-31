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
from pathlib import Path

from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import Refusal, find_refusals
from compiler.frontend.component_bindings import (
    register_associates,
    register_types,
    resolve_binding,
)
from compiler.frontend.kind_imports import KindImports
from compiler.frontend.kinds import KindScope
from compiler.frontend.openmp import list_directives
from compiler.frontend.resolver import (
    Origins,
    Resolver,
    find_implicit_types,
    list_brought_from,
)
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.source_scopes import (
    Binding,
    BindingRecord,
    KindSelector,
    Lookup,
    PartRecord,
    Routine,
    Scope,
    evaluate_kinds,
    make_schema_lookup,
)
from compiler.frontend.syntax import (
    AttributeStatements,
    find_dimension,
    find_entity_initializer,
    find_entity_shape,
    find_header,
    find_kind_selector,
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
    read_attribute_statements,
    read_entity_name,
    require_header,
    require_part,
)
from compiler.frontend.uses import (
    IEEE_MODULES,
    IEEE_NAMES,
    UseStatement,
    read_use_statement,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.kinds import DEFAULT_KIND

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


# What stands for the module in the identity of a routine that no module of the
# sources has.
# In this order: a routine of an intrinsic module, one without a module, a main
# program, and one that is declared without a body to call.
_INTRINSIC = "$intrinsic"
_EXTERNAL = "$external"
_PROGRAM = "$program"
_UNRESOLVED = "$unresolved_routine"

# What stands for the module in the resource of a dummy argument.
_ARGUMENT = "argument"

# The intrinsic modules whose USE brings routines and no variables.
_IEEE_USED = IEEE_MODULES | {"ieee_features"}

# The IEEE module that both others export the exception routines of.
_IEEE_EXCEPTIONS_MODULE = "ieee_exceptions"

# The IEEE routines that two intrinsic modules export as one: a USE of each
# under one local name is no ambiguity.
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

# The intrinsic routines that read the IEEE exception flags.
_IEEE_OBSERVERS = frozenset({"ieee_get_flag", "ieee_get_status"})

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

# How many type inspections one call's actual arguments may take.
_OPERATIONS = 4096


def _find_ieee_routine(identity: str) -> str | None:
    """
    Find the name of the routine of an IEEE module that an identity is of.

    For ``$intrinsic::ieee_arithmetic::ieee_is_nan`` it is ``ieee_is_nan``.
    Returns None for any other identity.
    """
    pieces = identity.split("::")
    if (
        len(pieces) == 3
        and pieces[0] == _INTRINSIC
        and pieces[1] in IEEE_MODULES
    ):
        return pieces[2]
    return None


def _find_ieee_export(identity: str) -> str | None:
    """
    Find the one identity of an IEEE exception routine exported by both modules.

    For ``$intrinsic::ieee_arithmetic::ieee_overflow`` it is
    ``$intrinsic::ieee_exceptions::ieee_overflow``. Returns None for any
    other identity.
    """
    name = _find_ieee_routine(identity)
    return (
        "::".join((_INTRINSIC, _IEEE_EXCEPTIONS_MODULE, name))
        if name in _IEEE_EXCEPTIONS
        else None
    )


def _can_resolve_call(origins: Origins) -> bool:
    """Conflicting lists or an outside wildcard obscure calls in this scope."""
    return not origins.conflicting_lists and all(
        item.listed for item in origins.outside_names
    )


def _blocks_lookup(scope: Scope, name: str) -> bool:
    """
    Stop lookup where a name cannot resolve to a variable.

    The name may denote an alias that is not followed or a routine of an
    intrinsic module.
    """
    return (
        name in scope.hidden
        or name in scope.intrinsic_routines
        or name in IEEE_NAMES
        and bool(scope.intrinsic_wildcards)
    )


def _read_declared_type(spec: Base, scope: Scope) -> tuple[str, int | None]:
    """
    Read the type and kind an ``Intrinsic_Type_Spec`` declares in a scope.

    For ``real(8)`` they are ``("real", 8)``. The kind is None where it cannot
    be evaluated yet.
    """
    try:
        return get_intrinsic_type_spec(
            spec, scope.kinds, SourceLocation(FileLine(str(scope.path)), ())
        )
    except CompilationError:
        return str(spec.items[0]).lower(), None


def _list_interface_names(node: Base) -> list[str]:
    """
    List the names of the routines whose interfaces an interface block gives.
    """
    return [
        get_routine_name(header)
        for item in list_children(node)
        if (header := find_header(item)) is not None
    ]


def _register_interface(scope: Scope, node: Base) -> bool:
    """
    Register what an interface block declares in a scope.

    Returns False for a block whose effect is not known.
    """
    start = require_part(node, "Interface_Stmt")
    abstract = start.items[0] == "ABSTRACT"
    generic = (
        str(start.items[0]).lower()
        if start.items[0] is not None and not abstract
        else None
    )
    members: list[tuple[str, str]] = []
    for item in list_children(node):
        if kind_of(item) == "Procedure_Stmt":
            members += [
                (scope.module, str(p).lower()) for p in item.items[0].items
            ]

    bodies_only = all(
        kind_of(item) in _INTERFACE_BODIES for item in list_children(node)
    )
    if abstract and bodies_only:
        # An abstract interface executes nothing and supplies no callable
        # implementation.
        # Keep its identifiers in the existing unresolved-routine namespace:
        # they shadow intrinsics/source targets, including through USE renames,
        # without granting direct or dummy-routine dispatch.
        scope.routine_arguments.update(_list_interface_names(node))
    elif generic and members:
        # Separate original interface blocks contribute to one generic; later
        # blocks must not hide earlier specifics.
        scope.generics.setdefault(generic, []).extend(members)
    elif generic is None and bodies_only:
        # An explicit external declaration executes nothing.
        # Keep its names as external/shadowing bindings; each call still needs
        # independent source/effect/interface authority.
        # An unrelated opaque declaration must not poison the effects of
        # numerical work elsewhere in this original routine.
        scope.externals.update(_list_interface_names(node))
    else:
        return False
    return True


def _register_procedure_declaration(scope: Scope, node: Base) -> bool:
    """
    Register the names of a procedure declaration statement in a scope.

    Returns False where the statement does more than name routines.
    """
    interface, attributes, entities = node.items
    if (
        kind_of(interface) != "Name"
        or attributes is not None
        or not all(kind_of(item) == "Name" for item in list_children(entities))
    ):
        return False

    # Merely declaring an ordinary dummy routine executes nothing.
    # An invocation still needs its own resolved source target; never infer its
    # effects from this type.
    scope.externals.update(
        str(item).lower() for item in list_children(entities)
    )
    return True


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
    ):
        """
        Analyse the sources at ``paths``.

        ``program_roots`` names the main programs (``$program::name``) whose
        bodies are analysed as routines.

        With ``shares_trees``, the passes can read the trees afterwards without
        parsing the sources again. Directives then stay where fparser puts them
        (see ``_attach_execution_directives``).
        """
        self._shares_trees = shares_trees
        self.depth_limit, self.routine_limit, self.operation_limit = (
            _DEPTH,
            1,
            _OPERATIONS,
        )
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

        # Which scope gives a name its meaning, in the modules of the sources.
        self.resolver = Resolver(
            lambda module: (
                self.modules[module].node if module in self.modules else None
            )
        )

        # Apply local call rules in each module before following its imports.
        self._calls = self.resolver.copy_with_lookup_rules(
            is_local=lambda module, name: (
                self._find_local_candidates(self.modules[module], name)
                is not None
            ),
            can_reexport=_can_resolve_call,
        )

        # What the names of variables and of derived types mean in the scopes.
        self.variables: Lookup[Binding] = Lookup(
            self.resolver,
            self.modules,
            lambda scope, name: scope.bindings.get(name),
            closed=_blocks_lookup,
        )
        self.derived_types = make_schema_lookup(self.resolver, self.modules)

        # The enclosing scope of each statement, by the identity of its node.
        self._source_scopes: dict[int, Scope] = {}

        # The routine each resolved CALL statement calls, by the identity of its
        # node.
        self.resolved_calls: dict[int, Routine] = {}

        inputs = SourceInputs(paths)
        self.sources = inputs.sources

        # Construct scopes belong to individual nodes.
        # The resident resolver must read the same trees as the export.
        self.texts = tuple(inputs.texts.values())
        self.trees: list[Base] = []

        # The declarations whose kinds are evaluated once the imports of their
        # scopes are known.
        self.kind_expressions: list[KindSelector] = []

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

        self._resolve_kinds()
        for routine in self.numerical_helpers.values():
            register_associates(self, routine)

        self.variables.remember()
        self.derived_types.remember()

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

                if kind_of(node) != "Module":
                    continue

                module = get_module_name(node)
                if module in self.modules:
                    raise CompilationError(f"duplicate source module {module}")

                self.modules[module] = Scope(module, filename, node)

        # One bound for the routines and declarations a lookup may pass: the
        # size of the sources.
        self.routine_limit = max(1, source_nodes)
        return external_nodes, program_nodes

    def _note_refusal(self, qualified: str, node: Base) -> None:
        """Note a routine that has a form that is not accepted."""
        refusal = self._refusals.get(id(node))
        if refusal is not None:
            self.refused[qualified] = refusal

    def _resolve_kinds(self) -> None:
        """
        Give every declaration the kind that its selector has once the scopes
        have the constants they import.
        """
        imports = KindImports(self)
        for scope in self.modules.values():
            imports.import_into(scope)
        for routine in self.routines.values():
            imports.import_into(routine.scope)
        for qualified, routine in self.numerical_helpers.items():
            if qualified not in self.routines:
                imports.import_into(routine.scope)
        evaluate_kinds(self.kind_expressions)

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
        parent.routines[name] = qualified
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
        binding = Binding(
            result,
            scope.qualified + "::" + result,
            base,
            width,
            0,
            declaring_scope=scope,
        )
        scope.bindings[result] = binding
        if (kind := find_kind_selector(prefix_type)) is not None:
            self.kind_expressions.append(KindSelector(binding, scope, kind))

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

                for target in self._list_candidates(
                    routine.scope, node.items[0]
                ):
                    if _find_ieee_routine(target) in _IEEE_OBSERVERS:
                        observers.append(qualified + " calls " + target)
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
        scope.kinds = KindScope(
            spec, scope.parent.kinds if scope.parent else None
        )
        attributes = read_attribute_statements(spec)
        issues: list[str] = []
        for node in list_children(spec):
            name = kind_of(node)
            if name == "Use_Stmt":
                self._register_ieee_use(scope, read_use_statement(node))
            elif name == "Interface_Block":
                if not _register_interface(scope, node):
                    issues.append("non-module generic interface is unavailable")
            elif name == "Procedure_Declaration_Stmt":
                if not _register_procedure_declaration(scope, node):
                    issues.append(
                        "procedure association or initialization requires source proof"
                    )
            elif name == "External_Stmt":
                scope.externals.update(
                    str(item).lower() for item in list_children(node.items[-1])
                )
            elif name == "Type_Declaration_Stmt":
                self._declare(scope, node, arguments, qualified, attributes)
            elif name not in attributes.names_by_kind and name not in {
                "Access_Stmt",
                "Implicit_Part",
                "Comment",
                "Derived_Type_Def",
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

        # An interface body can declare a dummy argument just as EXTERNAL can.
        scope.routine_arguments.update(scope.externals.intersection(arguments))
        register_types(scope, spec)
        return issues

    def _register_ieee_use(self, scope: Scope, use: UseStatement) -> None:
        """
        Register the routines that a USE statement of an IEEE module brings
        into a scope.

        What the USE statement of any other module brings, the resolver
        answers (see ``ScopeNames.imports``).
        """
        if use.module not in _IEEE_USED:
            return
        if not self.resolver.means_intrinsic_module(use):
            return

        # Standard intrinsic modules do not export mutable user storage which
        # could shadow a host capture.
        # Their calls still require explicit numerical/effect support below.
        for item in use.items:
            identity = "::".join((_INTRINSIC, use.module, item.remote))
            previous = scope.intrinsic_routines.get(item.local)
            if (
                previous is not None
                and previous != identity
                and (
                    _find_ieee_export(previous) is None
                    or _find_ieee_export(previous)
                    != _find_ieee_export(identity)
                )
            ):
                scope.ambiguous_imports.add(item.local)
            scope.intrinsic_routines[item.local] = identity
        if not use.only:
            scope.intrinsic_wildcards.add(use.module)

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
            (
                str(a.items[1]).lower()
                for a in attrs
                if kind_of(a) == "Intent_Attr_Spec"
            ),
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
        kind = None
        if isinstance(dtype, str):
            base, width = dtype.lower(), DEFAULT_KIND
        elif kind_of(dtype) == "Intrinsic_Type_Spec":
            base, width = _read_declared_type(dtype, owner)
            kind = find_kind_selector(dtype)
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
        binding = Binding(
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
        scope.bindings[variable] = binding
        if kind is not None:
            self.kind_expressions.append(KindSelector(binding, owner, kind))

    def _find_binding(self, scope: Scope, name: Base | str) -> Binding | None:
        """
        Find the variable that a name or a component reference means in a scope.

        Returns None where it means no variable that can be followed.
        """
        if isinstance(name, Base) and kind_of(name) == "Data_Ref":
            return resolve_binding(self, scope, name)
        return self.variables.resolve(scope, str(name).lower())

    def _find_local_candidates(
        self, scope: Scope, name: str
    ) -> list[str] | None:
        """Find the routines a scope itself names, None to consult imports."""
        if name in scope.bindings or name in scope.hidden:
            return []

        if name in scope.routine_arguments:
            # Propagate a noncallable/unresolved declaration through USE and
            # reexports.
            # An empty result would permit a caller to fall back to a
            # same-spelling host or external implementation accidentally.
            return [
                "::".join(
                    (
                        _UNRESOLVED,
                        getattr(scope, "qualified", scope.module),
                        name,
                    )
                )
            ]

        if name in scope.intrinsic_routines:
            return [scope.intrinsic_routines[name]]

        if name in scope.routines:
            return [scope.routines[name]]

        # A USE statement that renames the name brings it under the new one
        # alone (Fortran 2018, 14.2.2).
        if name in IEEE_NAMES and scope.intrinsic_wildcards:
            wildcards = [
                brought.module
                for brought in list_brought_from(
                    self.resolver.find_scope_names(scope.node).imports, name
                )
                if not brought.listed
                and brought.module in scope.intrinsic_wildcards
            ]
            if wildcards:
                return ["::".join((_INTRINSIC, min(wildcards), name))]

        external = f"{_EXTERNAL}::{name}"
        if name in scope.externals:
            return (
                [external]
                if external in self.routines or external in self.functions
                else []
            )

        if name in scope.generics:
            found = [m + "::" + p for m, p in scope.generics[name]]
            unsure = any(
                self._may_name_other_routine(scope, *specific)
                for specific in scope.generics[name]
            )
            if unsure:
                found.append("::".join((_UNRESOLVED, scope.module, name)))
            return found

        return None

    def _may_name_other_routine(
        self, scope: Scope, module: str, name: str
    ) -> bool:
        """
        Tell whether an interface of a scope may name another routine by
        ``name`` than the one that ``module`` writes: an internal routine, or
        one that USE brings.
        """
        if name in scope.routines:
            meant = [scope.routines[name]]
        elif name in scope.generics:
            # The lookup finds the generic instead.
            meant = []
        else:
            meant = self._list_candidates(scope, name)
        return meant != [f"{module}::{name}"]

    def _list_candidates(self, scope: Scope, name: Base | str) -> list[str]:
        """
        List the routines that a name may mean, such as ``["flow::scale"]``.

        The list is empty if FTC finds none. An entry that begins with
        ``_UNRESOLVED`` stands for a routine that FTC cannot tell.

        For a generic name, the list has the routines that the interfaces of
        the innermost scope with that name give, each taken for one of that
        scope's module. If one of them may be another routine, such an entry is
        added. Routines that USE or a host adds to the interfaces are missing.
        """
        name = str(name).lower()
        while True:
            local = self._find_local_candidates(scope, name)
            if local is not None:
                return local

            names = self.resolver.find_scope_names(scope.node)
            if names.mentions(name) or name in scope.ambiguous_imports:
                return []

            origins = self._calls.find_brought_origins(names.imports, name)
            if origins is None or not _can_resolve_call(origins):
                return []

            found = [
                item.module + "::" + item.original_name
                for item in origins.outside_names
            ]

            for declared in origins.declared:
                if declared.module is not None:
                    found.extend(
                        self._find_local_candidates(
                            self.modules[declared.module], declared.name
                        )
                        or ()
                    )

            if found:
                return sorted(set(found))
            if names.includes or origins.declared:
                return []
            if scope.parent is None:
                external = f"{_EXTERNAL}::{name}"
                return (
                    [external]
                    if external in self.routines or external in self.functions
                    else []
                )
            scope = scope.parent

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
            names = self.resolver.find_scope_names(scope.node)
            if names.includes or self.resolver.may_bring_unknown_names(
                names.imports
            ):
                return True
            scope = scope.parent
        return False
