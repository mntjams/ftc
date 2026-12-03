"""Bounded source effects for native calls, independent of numerical lowering.

This analysis never executes bounds or rewrites original calls. Its sections are
conservative whole resources; logical array subscripts are retained as evidence,
not mistaken for physical transfer coordinates. Unknown effects are boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import (
    register_associates,
    register_types,
    resolve_binding,
)
from compiler.frontend.kind_imports import KindImports
from compiler.frontend.kinds import INTRINSIC_KINDS, KindScope
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.source_scopes import (
    Binding,
    BindingRecord,
    KindSelector,
    PartRecord,
    Resolver,
    Routine,
    Scope,
    evaluate_kinds,
    exported,
    schemas,
    use_sources,
)
from compiler.frontend.syntax import (
    children_of,
    declared_type,
    kind_of,
    kind_selected,
    part_of,
    required_part,
)
from compiler.frontend.uses import (
    IEEE_MODULES,
    IEEE_NAMES,
    UseStatement,
    use_statement,
)
from compiler.ir import CompilationError, SourceLocation

if TYPE_CHECKING:
    from compiler.scopes.resident_entries import _BoundProcedures

__all__ = [
    "Binding",
    "BindingRecord",
    "PartRecord",
    "Routine",
    "Scope",
    "SourceEffects",
]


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


# What stands for the module in the identity of a procedure that no module of the sources has: one of an intrinsic
# module, one without a module, a main program, and one that is declared without a body to call.
_INTRINSIC = "$intrinsic"
_EXTERNAL = "$external"
_PROGRAM = "$program"
_UNRESOLVED = "$unresolved_procedure"
# What stands for the module in the resource of a dummy argument.
_ARGUMENT = "argument"
# The subprograms a module or a procedure contains.
_SUBPROGRAMS = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})
# The intrinsic modules whose USE brings procedures and no variables, and the one of them that both others
# export the exception procedures of.
_IEEE_USED = IEEE_MODULES | {"ieee_features"}
_IEEE_EXCEPTIONS_MODULE = "ieee_exceptions"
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
# The intrinsic procedures that read the IEEE exception flags.
_IEEE_OBSERVERS = frozenset({"ieee_get_flag", "ieee_get_status"})
# The parts of an interface block that declares procedures without implementing or naming any.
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
# How many type inspections one call's actual arguments may take, unless a consumer says.
_OPERATIONS = 4096


def _ieee_procedure(identity: str) -> str | None:
    """The name of the procedure of an IEEE module that an identity is of, or None."""
    pieces = identity.split("::")
    if (
        len(pieces) == 3
        and pieces[0] == _INTRINSIC
        and pieces[1] in IEEE_MODULES
    ):
        return pieces[2]
    return None


def _ieee_export(identity: str) -> str | None:
    """The one identity of an IEEE exception procedure exported by both modules, or None."""
    name = _ieee_procedure(identity)
    return (
        "::".join((_INTRINSIC, _IEEE_EXCEPTIONS_MODULE, name))
        if name in _IEEE_EXCEPTIONS
        else None
    )


def _names_no_variable(scope: Scope, name: str) -> bool:
    """Whether a scope gives a name a meaning that is no variable: an alias that is not followed, or a procedure
    of an intrinsic module."""
    return (
        name in scope.hidden
        or name in scope.intrinsic_procedures
        or name in IEEE_NAMES
        and bool(scope.intrinsic_wildcards)
    )


def _declared(spec: Base, scope: Scope) -> tuple[str, int | None]:
    """The type and kind an ``Intrinsic_Type_Spec`` declares in a scope; no kind where it cannot be evaluated yet."""
    try:
        return declared_type(spec, scope.kinds, SourceLocation(str(scope.path)))
    except CompilationError:
        return str(spec.items[0]).lower(), None


def _interface_names(node: Base) -> list[str]:
    """The names of the procedures whose interfaces an interface block gives."""
    headers = (
        part_of(item, "Subroutine_Stmt")
        if kind_of(item) == "Subroutine_Body"
        else part_of(item, "Function_Stmt")
        if kind_of(item) == "Function_Body"
        else None
        for item in children_of(node)
    )
    return [
        str(header.items[1]).lower() for header in headers if header is not None
    ]


def _interface(scope: Scope, node: Base) -> bool:
    """Take what an interface block declares into a scope; False for a block whose effect is not known."""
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
                (scope.module, str(p).lower()) for p in item.items[0].items
            ]
    bodies_only = all(
        kind_of(item) in _INTERFACE_BODIES for item in children_of(node)
    )
    if abstract and bodies_only:
        # An abstract interface executes nothing and supplies no
        # callable implementation. Keep its identifiers in the
        # existing unresolved-procedure namespace: they shadow
        # intrinsics/source targets, including through USE renames,
        # without granting direct or dummy-procedure dispatch.
        scope.procedure_arguments.update(_interface_names(node))
    elif generic and members:
        # Separate original interface blocks contribute to one
        # generic; later blocks must not hide earlier specifics.
        scope.generics.setdefault(generic, []).extend(members)
    elif generic is None and bodies_only:
        # An explicit external declaration executes nothing. Keep
        # its names as external/shadowing bindings; each call still
        # needs independent source/effect/interface authority. An
        # unrelated opaque declaration must not poison the effects
        # of numerical work elsewhere in this original routine.
        scope.externals.update(_interface_names(node))
    else:
        return False
    return True


def _procedure_declaration(
    scope: Scope, node: Base, arguments: Sequence[str]
) -> bool:
    """Take the names of a procedure declaration statement into a scope; False where it does more than name them."""
    interface, attributes, entities = node.items
    if (
        kind_of(interface) != "Name"
        or attributes is not None
        or not all(kind_of(item) == "Name" for item in children_of(entities))
    ):
        return False
    # Merely declaring an ordinary dummy procedure executes
    # nothing. An invocation still needs its own resolved
    # source target; never infer its effects from this type.
    names = {str(item).lower() for item in children_of(entities)}
    scope.procedure_arguments.update(names.intersection(arguments))
    scope.externals.update(names)
    return True


class SourceEffects:
    # Set by a consumer: whether a field of the elements of a rank-one array of derived type is one array resource,
    # and whether a fixed scalar field of an element of a native array is native metadata (``component_access``).
    element_fields = False
    _native_metadata = False
    # Kept by ``scopes.resident_entries`` once worked out: the last names of all procedures, and what derived types
    # bind (``hasattr`` tells whether it has been).
    procedure_names: set[str]
    bound_procedures: _BoundProcedures

    def __init__(
        self,
        paths: Iterable[Path],
        *,
        operations: int = _OPERATIONS,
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
        # What the names of variables and of derived types mean in the scopes.
        self.variables: Resolver[Binding] = Resolver(
            self.modules,
            lambda scope, name: scope.bindings.get(name),
            lambda binding: binding.root,
            closed=_names_no_variable,
        )
        self.derived_types = schemas(self.modules)
        # The scope of each statement of a BLOCK or ASSOCIATE construct, by the identity of its node.
        self._source_scopes: dict[int, Scope] = {}
        # The procedure each resolved CALL statement calls, by the identity of its node.
        self.resolved_calls: dict[int, Routine] = {}
        inputs = SourceInputs(paths)
        self.sources = inputs.sources
        # The declarations whose kinds are evaluated once the imports of their scopes are known.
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
            scope.issues = self._specification(scope)
            if scope.module == _ARGUMENT:
                scope.issues.append(
                    "source module name argument collides with canonical dummy resources"
                )
        for scope in self.modules.values():
            for node in children_of(
                part_of(scope.node, "Module_Subprogram_Part")
            ):
                if kind_of(node) in _SUBPROGRAMS:
                    self._register_procedure(scope, node)
        for filename, node in external_nodes:
            self._register_procedure(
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
        """Parse the sources and take their modules; the subroutines of no module and the main programs asked for.

        The functions of no module are known by name only.
        """
        external_nodes: list[tuple[Path, Base]] = []
        program_nodes: list[tuple[Path, Base]] = []
        source_nodes = 0
        for filename in inputs.paths:
            tree = inputs.parse(filename)
            for node in children_of(tree):
                if (
                    kind_of(node) == "Main_Program"
                    and (statement := part_of(node, "Program_Stmt")) is not None
                    and f"{_PROGRAM}::{str(statement.items[1]).lower()}"
                    in program_roots
                ):
                    program_nodes.append((filename, node))
                elif kind_of(node) == "Subroutine_Subprogram":
                    external_nodes.append((filename, node))
                elif kind_of(node) == "Function_Subprogram":
                    name = f"{_EXTERNAL}::{str(required_part(node, 'Function_Stmt').items[1]).lower()}"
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
        return external_nodes, program_nodes

    def _resolve_kinds(self) -> None:
        """Give every declaration the kind that its selector has once the scopes have the constants they import."""
        imports = KindImports(self)
        for scope in self.modules.values():
            imports.into(scope)
        for routine in self.routines.values():
            imports.into(routine.scope)
        for qualified, routine in self.numerical_helpers.items():
            if qualified not in self.routines:
                imports.into(routine.scope)
        evaluate_kinds(self.kind_expressions)

    def _register_procedure(
        self, parent: Scope, node: Base, *, source_kind: str = "module"
    ) -> None:
        """Take a subroutine or a function of a module, of a procedure or of no module, and what it contains.

        ``source_kind`` says which of these a subroutine is; a function says it for itself.
        """
        _attach_execution_directives(node)
        function = kind_of(node) == "Function_Subprogram"
        stmt = required_part(
            node, "Function_Stmt" if function else "Subroutine_Stmt"
        )
        name = str(stmt.items[1]).lower()
        qualified = getattr(parent, "qualified", parent.module) + "::" + name
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError("duplicate source procedure " + qualified)
        child = Scope(
            parent.module,
            parent.path,
            node,
            parent if source_kind != "external" else None,
        )
        child.qualified = qualified
        parent.procedures[name] = qualified
        arguments = tuple(
            str(argument).lower() for argument in children_of(stmt.items[2])
        )
        issues = parent.issues + self._specification(
            child, arguments, qualified
        )
        # Its internal procedures see what it declares: what is wrong with that is wrong for them.
        child.issues = list(issues)
        if function:
            self.functions.add(qualified)
            self._declare_result(child, stmt)
            source_kind = "internal_function" if parent.parent else "function"
        routine = Routine(
            child,
            arguments,
            part_of(node, "Execution_Part"),
            qualified,
            issues,
            source_kind,
        )
        if not function:
            self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(child, node)

    def _declare_result(self, scope: Scope, stmt: Base) -> None:
        """Declare the result of a function whose type its FUNCTION statement gives."""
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
        if prefix_type is None or result in scope.bindings:
            return
        base, width = _declared(prefix_type, scope)
        binding = Binding(
            result,
            scope.qualified + "::" + result,
            base,
            width,
            0,
            declaring_scope=scope,
        )
        scope.bindings[result] = binding
        if (kind := kind_selected(prefix_type)) is not None:
            self.kind_expressions.append(KindSelector(binding, scope, kind))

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
        qualified = f"{_PROGRAM}::{name}"
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError(
                "duplicate original program source " + qualified
            )
        scope = Scope(_PROGRAM, filename, node)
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

    def _register_internal(self, parent: Scope, node: Base) -> None:
        for child in children_of(part_of(node, "Internal_Subprogram_Part")):
            if kind_of(child) in _SUBPROGRAMS:
                self._register_procedure(parent, child, source_kind="internal")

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
                    if _ieee_procedure(target) in _IEEE_OBSERVERS:
                        observers.append(qualified + " calls " + target)
        return tuple(sorted(set(observers)))

    def _specification(
        self,
        scope: Scope,
        arguments: Sequence[str] = (),
        qualified: str | None = None,
    ) -> list[str]:
        """Take the declarations of a scope's specification part; what of it is not understood, as issues."""
        spec = part_of(scope.node, "Specification_Part")
        scope.kinds = KindScope(
            spec, scope.parent.kinds if scope.parent else None
        )
        issues: list[str] = []
        for node in children_of(spec):
            name = kind_of(node)
            if name == "Use_Stmt":
                self._use(scope, use_statement(node))
            elif name == "Interface_Block":
                if not _interface(scope, node):
                    issues.append("non-module generic interface is unavailable")
            elif name == "Procedure_Declaration_Stmt":
                if not _procedure_declaration(scope, node, arguments):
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
                self._declare(scope, node, arguments, qualified)
            elif name not in {"Implicit_Part", "Comment", "Derived_Type_Def"}:
                issues.append(f"specification effect unavailable: {name}")
        register_types(scope, spec)
        return issues

    def _use(self, scope: Scope, use: UseStatement) -> None:
        """Take what a USE statement brings into a scope: procedures of an IEEE module, or names of a module."""
        if (
            use.module in _IEEE_USED
            and use.nature != "non_intrinsic"
            and (use.nature == "intrinsic" or use.module not in self.modules)
        ):
            # Standard intrinsic modules do not export mutable user
            # storage which could shadow a host capture. Their calls
            # still require explicit numerical/effect support below.
            for item in use.items:
                identity = "::".join((_INTRINSIC, use.module, item.remote))
                previous = scope.intrinsic_procedures.get(item.local)
                if (
                    previous is not None
                    and previous != identity
                    and (
                        _ieee_export(previous) is None
                        or _ieee_export(previous) != _ieee_export(identity)
                    )
                ):
                    scope.ambiguous_imports.add(item.local)
                scope.intrinsic_procedures[item.local] = identity
            if not use.only:
                scope.intrinsic_wildcards.add(use.module)
            return
        if use.module in INTRINSIC_KINDS and use.nature != "non_intrinsic":
            return
        renamed = {item.remote for item in use.items if item.renamed}
        for item in use.items:
            previous = scope.imports.get(item.local)
            if previous is not None and previous != (use.module, item.remote):
                # Do not arbitrarily choose between explicit local
                # names. A later canonical-export merge can admit
                # aliases that are proven to name the same entity.
                scope.ambiguous_imports.add(item.local)
            scope.imports[item.local] = use.module, item.remote
        if not use.only:
            if use.module in scope.wildcard_exclusions:
                scope.wildcard_exclusions[use.module].intersection_update(
                    renamed
                )
            else:
                scope.wildcards.append(use.module)
                scope.wildcard_exclusions[use.module] = renamed

    def _declare(
        self,
        scope: Scope,
        node: Base,
        arguments: Sequence[str],
        qualified: str | None,
    ) -> None:
        """Bind the entities of a type declaration statement in a scope."""
        dtype, attrs, entities = node.items
        intrinsic = kind_of(dtype) == "Intrinsic_Type_Spec"
        base, width = (
            _declared(dtype, scope) if intrinsic else (str(dtype).lower(), None)
        )
        attrs = tuple(children_of(attrs))
        flags = frozenset(str(a).split("(")[0].lower() for a in attrs)
        dimension = next(
            (a.items[1] for a in attrs if kind_of(a) == "Dimension_Attr_Spec"),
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
                if shape is not None and kind_of(shape) == "Assumed_Size_Spec"
                else tuple(children_of(shape))
            )
            lower_nodes = tuple(
                d.items[1] if kind_of(d) == "Assumed_Size_Spec" else d.items[0]
                for d in dimensions
            )
            lowers = tuple(
                str(lower) if lower is not None else "1"
                for lower in lower_nodes
            )
            persistent = "save" in flags or (
                initializer is not None and "parameter" not in flags
            )
            attributes = flags | ({"save"} if persistent else set[str]())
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
                intent,
                frozenset(attributes),
                lowers,
                lower_nodes,
                dimensions,
                declaring_scope=scope,
            )
            scope.bindings[variable] = binding
            if intrinsic and (kind := kind_selected(dtype)) is not None:
                self.kind_expressions.append(KindSelector(binding, scope, kind))

    # Whether a module makes one of its names accessible, under the name consumers call it by.
    _exported = staticmethod(exported)

    def _binding(self, scope: Scope, name: Base | str) -> Binding | None:
        """The variable that a name or a component reference means in a scope, or None."""
        if kind_of(name) == "Data_Ref":
            return resolve_binding(self, scope, name)
        return self.variables.resolve(scope, str(name).lower())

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
                "::".join(
                    (
                        _UNRESOLVED,
                        getattr(scope, "qualified", scope.module),
                        name,
                    )
                )
            ]
        if name in scope.intrinsic_procedures:
            return [scope.intrinsic_procedures[name]]
        if name in scope.procedures:
            return [scope.procedures[name]]
        if name in IEEE_NAMES and scope.intrinsic_wildcards:
            return [
                "::".join(
                    (_INTRINSIC, sorted(scope.intrinsic_wildcards)[0], name)
                )
            ]
        external = f"{_EXTERNAL}::{name}"
        if name in scope.externals:
            return (
                [external]
                if external in self.routines or external in self.functions
                else []
            )
        if name in scope.generics:
            return [m + "::" + p for m, p in scope.generics[name]]
        sources = use_sources(scope, name)
        if sources is None:
            return []
        found: list[str] = []
        for module, remote in sources:
            if module not in self.modules:
                if module in scope.wildcards:
                    return []
                found.append(module + "::" + remote)
                continue
            if not exported(self.modules[module], remote):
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
        module = self.modules.get(_ARGUMENT)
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
