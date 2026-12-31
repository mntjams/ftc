"""
Write the loops of entry nests, and the helpers they call, as an entry holds
them.

An entry is a routine of its own. What the loops name comes to it as arguments
under names of its own, arrays with their lower bounds beside them, and the
helpers the loops call stand in it as copies. ``Interface`` says what an entry
is given and how it names it; ``Rewriter`` writes the statements accordingly.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from textwrap import dedent
from typing import Any, ClassVar, NamedTuple, overload

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base

from compiler.frontend.arguments import find_sole_actual
from compiler.frontend.component_bindings import (
    find_component_access,
    find_source_scope,
)
from compiler.frontend.kind_imports import evaluate_integer_literal_kind
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    find_dimension,
    find_entity_shape,
    find_parent_of_kind,
    find_part,
    get_argument_list,
    get_designator,
    get_first_line,
    get_header_prefix,
    get_parent,
    get_reference_name,
    get_routine_name,
    has_result_clause,
    is_declared_pure,
    kind_of,
    list_children,
    parse_alone,
    require_part,
)
from compiler.ir import CompilationError, FileLine
from compiler.ir.integers import fits_integer
from compiler.scopes.constant_parameters import (
    ConstantParameters,
    evaluate_integer_constant,
)
from compiler.scopes.helper_closure import (
    is_intrinsic_shadowed,
    is_same_named,
    resolve_helper_actuals,
)
from compiler.scopes.numerical import (
    ARRAY_INQUIRIES,
    DEFAULT_INTEGER,
    DEFAULT_LOGICAL,
    LASTING,
    LOGICAL_TYPES,
    NUMERIC_TYPES,
    UNCERTAIN,
    find_known_access,
)
from compiler.scopes.section_operations import expand_full_sections
from compiler.source_analysis.associations import (
    Scopes,
)
from compiler.source_analysis.line_maps import map_printed_lines
from compiler.source_analysis.syntax_queries import is_whole_axis

# How the flags are named that stand for stored LOGICAL words in calls.
# A number follows, such as ``fort_region_flag_0``.
_FLAG_PREFIX = "fort_region_flag_"

# MIN and MAX, which an entry is given with two operands at a time.
FOLDED_INTRINSICS = frozenset({"min", "max"})

# Raised where a helper names, other than by its elements, an array dummy
# argument that declares lower bounds.
ELEMENT_REFERENCES = (
    "inline helper arrays with lower bounds require element references"
)


class _Text:
    """
    Statements written as they are, in place of one statement of a tree that is
    only written out.
    """

    def __init__(self, text: str):
        self.text = text

    def tofortran(self, tab: str = "", isfix: bool | None = None) -> str:
        """
        Write the statements with ``tab`` ahead of each line.

        fparser calls this method, by this name, on every part of a tree that
        it writes out.
        """
        return "\n".join(tab + line for line in self.text.split("\n"))

    def __str__(self) -> str:
        return self.text


def is_logical_field(binding: Binding) -> bool:
    """
    Check whether a binding is a default LOGICAL field of the elements of a
    list.

    The entry reads the words that such a field is stored in.
    """
    return "element_field" in binding.attributes and binding.dtype == "logical"


def has_logical_words(binding: Binding) -> bool:
    """
    Check whether an entry is given a binding as INTEGER words.

    That holds for a default LOGICAL array and for a LOGICAL field of the
    elements of a list.
    """
    return (
        is_logical_field(binding)
        or (binding.dtype, binding.kind) == DEFAULT_LOGICAL
        and bool(binding.rank)
    )


def write_type_spec(binding: Binding) -> str:
    """
    Write the type spec that an entry declares for a binding.

    It is ``integer``, ``logical`` or a REAL with its kind, such as
    ``real(8)``; for what the entry is given as INTEGER words it is
    ``integer``.
    """
    # The numerical ABI uses default INTEGER and its C-bool LOGICAL model.
    # Their original kinds are checked where the entry's interface is made.
    # Real temporaries must retain their precision as well as the array/scalar
    # captures.
    if has_logical_words(binding):
        return "integer"
    return (
        binding.dtype
        if binding.dtype in {"integer", "logical"}
        else f"{binding.dtype}({binding.kind})"
    )


def is_element_count(binding: Binding, reference: Base) -> bool:
    """
    Check whether ``reference`` names an array of derived type only to ask for
    its extent or its bounds.

    That is as the first argument of SIZE without DIM, or of SIZE, LBOUND or
    UBOUND along one of its dimensions: ``size(cells)`` or ``ubound(cells, 1)``.
    """
    inquiry = find_parent_of_kind(
        get_parent(reference), "Intrinsic_Function_Reference"
    )
    if not (
        binding.rank >= 1
        and str(binding.dtype).lower().startswith("type")
        and (kind_of(reference) == "Name" or "list" in binding.attributes)
        and inquiry is not None
    ):
        return False

    intrinsic = get_reference_name(inquiry)
    arguments = list_children(get_argument_list(inquiry))
    if not arguments or arguments[0] is not reference:
        return False

    if intrinsic == "size" and len(arguments) == 1:
        return True

    dimension = str(arguments[1]).strip() if len(arguments) == 2 else ""
    return (
        intrinsic in {"size", "lbound", "ubound"}
        and dimension.isdigit()
        and 1 <= int(dimension) <= binding.rank
    )


class ValuedElement(NamedTuple):
    """One element of a short array that comes to an entry as a value."""

    # The element as a scalar capture, named as the source writes the element,
    # such as ``w(1,2)``.
    binding: Binding

    subscript: tuple[int, ...]


class Valued(NamedTuple):
    """
    A short array that an entry only reads, whose elements come to it as values.
    """

    array: Binding
    elements: tuple[ValuedElement, ...]


@dataclass
class Interface:
    """
    What an entry is given and what it keeps for itself, with the names of both.
    """

    # The entry's own variables, by resource: the scalars the loops set, the
    # private arrays and the short arrays of modules.
    private: dict[str, Binding]

    # The names that are taken in the entry.
    occupied: set[str]

    # The constants that the entry declares or is given.
    constants: ConstantParameters

    # What the entry is given as arguments, by resource.
    captures: dict[str, Binding]

    # The short arrays whose elements come as values, by resource: each with its
    # elements.
    valued: dict[str, Valued]

    # The resources of the short arrays that are a module's.
    module_values: set[str]

    # The name of each capture in the entry, by resource.
    capture_names: dict[str, str] = field(default_factory=lambda: {})

    # The captured arrays, by their names in the entry.
    arrays: dict[str, Binding] = field(default_factory=lambda: {})

    # The name of the lower bound of each axis of a captured array, by the
    # array's name in the entry and the number of the axis, counted from one.
    lowers: dict[tuple[str, int], str] = field(default_factory=lambda: {})

    # The name of each helper's copy, by the helper's qualified name.
    helper_names: dict[str, str] = field(default_factory=lambda: {})

    # Lower bounds by the id of the helper's array dummy binding.
    # A name stands for a scalar dummy whose value comes from each call.
    helper_lowers: dict[int, tuple[int | str, ...]] = field(
        default_factory=lambda: {}
    )


def _write_reference(name: str, subscripts: Sequence[str]) -> str:
    """
    Write an element or a section of the array ``name`` with its subscripts,
    such as ``a(i,2)``.
    """
    return name + "(" + ",".join(subscripts) + ")"


def _build_truth(word: str) -> Base:
    """
    Build the LOGICAL value that a stored word stands for: ``(word /= 0)``.
    """
    return parse_alone(F.Parenthesis, "(" + word + " /= 0)")


def _write_store(condition: object, word: str) -> str:
    """
    Write the statements that store a LOGICAL value as the word that is one or
    zero.
    """
    return dedent(f"""\
        IF ({condition}) THEN
          {word} = 1
        ELSE
          {word} = 0
        END IF""")


def _build_last_index(lower: str, name: str, axis: int) -> Base:
    """
    Build the upper bound of an axis of a captured array from the name of its
    lower bound and its extent.

    For the first axis of ``a`` it is
    ``(fort_region_lb_a_1 + (SIZE(a, 1) - 1))``.
    """
    return parse_alone(F.Level_2_Expr, f"({lower} + (SIZE({name},{axis}) - 1))")


class _Flag(NamedTuple):
    """
    A LOGICAL variable that stands for a stored word in a call that may change
    it.
    """

    name: str

    # The stored word as the entry writes it, such as
    # ``mask((i) - fort_region_lb_mask_1 + 1)``.
    word: str

    # The INTENT of the dummy argument that the call hands the word to: "out"
    # or "inout", and "inout" where the dummy argument declares none.
    intent: str


@dataclass
class WrittenLines:
    """Lines of an **Entry**'s source, each with the line it came from."""

    lines: list[str] = field(default_factory=lambda: [])
    line_map: list[FileLine] = field(default_factory=lambda: [])

    def add(self, text: str, place: FileLine) -> None:
        """Add the lines of ``text``, all written from ``place``."""
        added = text.split("\n")
        self.add_lines(added, [place] * len(added))

    def add_lines(
        self, lines: Sequence[str], line_map: Sequence[FileLine]
    ) -> None:
        """Add ``lines``, each written from its place in ``line_map``."""
        self.lines.extend(lines)
        self.line_map.extend(line_map)

    def extend(self, other: WrittenLines) -> None:
        """Add the lines of ``other`` with their places."""
        self.add_lines(other.lines, other.line_map)


class Rewriter:
    """
    Writes the loops of entry nests and the helpers they call as an entry
    holds them.

    Captures go by their names in the entry, arrays are subscripted from one,
    helpers are called by the names of their copies, and constants are the
    entry's own or literal. A tree that is rewritten is left as it is: the
    result is a copy, which is only written out.
    """

    def __init__(
        self,
        analysis: SourceEffects,
        routine: Routine,
        bodies: Sequence[tuple[Routine, Base | None]],
        interface: Interface,
        scopes: Scopes,
    ) -> None:
        self.analysis, self.routine, self.bodies, self.interface = (
            analysis,
            routine,
            bodies,
            interface,
        )

        # Those of the routine.
        self.scopes = scopes

        # The index variables of whole-array sections.
        self.section_variables: list[str] = []

        # The conditions under which the sections conform.
        self.section_guards: list[str] = []

        # Flags that stand for LOGICAL fields in calls that may change them.
        self.flag_variables: list[str] = []

    def rewrite_indices(
        self, name: str, indices: Sequence[Any], owner: Routine
    ) -> list[str]:
        """
        Rewrite the subscripts of a captured array to count from one in each
        axis, as the entry holds the array.

        ``name`` is the array's name in the entry, and ``indices`` are the
        subscripts as ``owner`` writes them. For ``a(i, 2:n)``, where the entry
        is given the lower bounds of ``a`` as ``fort_region_lb_a_1`` and
        ``fort_region_lb_a_2``, they are:

            (i) - fort_region_lb_a_1 + 1
            (2) - fort_region_lb_a_2 + 1 : (n) - fort_region_lb_a_2 + 1 : 1

        Raises an error where the number of subscripts is not the rank of the
        array, and for a section whose stride is not a nonzero constant.
        """
        if len(indices) != self.interface.arrays[name].rank:
            raise CompilationError(
                "inline numerical array accesses require rank-preserving indices"
            )

        rendered: list[str] = []
        for axis, index in enumerate(indices, 1):
            lower = self.interface.lowers[name, axis]

            if kind_of(index) != "Subscript_Triplet":
                rendered.append(f"({self.rewrite(index, owner)}) - {lower} + 1")
                continue

            start, stop, step = index.items
            try:
                stride = (
                    1 if step is None else owner.scope.evaluate_constant(step)
                )
            except CompilationError as error:
                raise CompilationError(
                    "inline array slices require a constant nonzero stride"
                ) from error

            if not fits_integer(stride) or not stride:
                raise CompilationError(
                    "inline array slices require a constant nonzero INTEGER stride"
                )

            original_lower = F.Name(lower)
            original_upper = _build_last_index(lower, name, axis)

            # Fortran uses declared bounds for omitted endpoints regardless of
            # stride.
            # In particular, a(::-1) need not denote a reversed array.
            start = original_lower if start is None else start
            stop = original_upper if stop is None else stop

            # Omitted endpoints above already use normalized descriptor names;
            # transform only original expressions, never synthetic source names.
            first = (
                str(start)
                if start is original_lower or start is original_upper
                else str(self.rewrite(start, owner))
            )
            last = (
                str(stop)
                if stop is original_lower or stop is original_upper
                else str(self.rewrite(stop, owner))
            )
            rendered.append(
                f"({first}) - {lower} + 1 : ({last}) - {lower} + 1 : {stride}"
            )
        return rendered

    def find_stored_word(self, value: Base, owner: Routine) -> str | None:
        """
        Find the word that a LOGICAL value is stored in, as the entry names it.

        ``value`` is an element of a default LOGICAL array, or a LOGICAL field
        of one element of a list. For ``mask(i)`` the word is
        ``mask((i) - fort_region_lb_mask_1 + 1)``. Returns None for any other
        expression, and for an array or a field that is no capture.
        """
        captures, names = self.interface.captures, self.interface.capture_names
        if kind_of(value) == "Part_Ref" and kind_of(value.items[0]) == "Name":
            # An element of a default LOGICAL array.
            array = self.analysis._find_binding(owner.scope, value.items[0])
            if (
                array is None
                or array.root not in captures
                or not has_logical_words(array)
                or is_logical_field(array)
            ):
                return None
            return _write_reference(
                names[array.root],
                self.rewrite_indices(
                    names[array.root], list_children(value.items[1]), owner
                ),
            )

        if kind_of(value) != "Data_Ref":
            return None

        access = find_known_access(
            self.analysis,
            find_source_scope(self.analysis, value, owner.scope),
            value,
        )
        if (
            access is None
            or not is_logical_field(access.binding)
            or access.binding.root not in captures
            or not access.indices
        ):
            return None

        name = names[access.binding.root]
        return _write_reference(
            name, self.rewrite_indices(name, access.indices, owner)
        )

    @overload
    def rewrite(
        self, value: Sequence[Any], owner: Routine
    ) -> Sequence[Any]: ...

    @overload
    def rewrite(self, value: object, owner: Routine) -> object: ...

    def rewrite(self, value: object, owner: Routine) -> object:
        """
        Rewrite a tree of ``owner`` as the entry writes it.

        Returns a copy and leaves the tree as it is. ``value`` is a node of the
        tree, a tuple or a list of nodes, or what else a node holds (a string
        or None), which is returned as it is.
        """
        if isinstance(value, (tuple, list)):
            return type(value)(self.rewrite(child, owner) for child in value)

        if not isinstance(value, Base):
            return value

        by_kind = self._BY_KIND.get(kind_of(value))
        rewritten = by_kind(self, value, owner) if by_kind is not None else None
        return (
            self._rewrite_children(value, owner)
            if rewritten is None
            else rewritten
        )

    def write_helper_source(
        self, qualified: str, helper: Routine
    ) -> WrittenLines:
        """
        Write the lines of a helper's copy in the entry, each with the line of
        the helper it was written from.

        They are its SUBROUTINE or FUNCTION statement, its declarations, its
        statements and its END. The statement has the name of the copy and
        says PURE. ``qualified`` is the helper's qualified name. For a helper
        ``scale`` whose array dummy argument is declared ``arr(0:)``:

            PURE SUBROUTINE fort_helper_0(arr, val)
            REAL(KIND = 8), INTENT(INOUT) :: arr(:)
            REAL(KIND = 8), INTENT(IN) :: val
            arr((0) - (0) + 1) = arr((0) - (0) + 1) * val
            end subroutine
        """
        statement = find_part(
            helper.scope.node, "Subroutine_Stmt"
        ) or require_part(helper.scope.node, "Function_Stmt")
        header = copy.copy(statement)
        prefix = self.rewrite(get_header_prefix(statement), helper)
        if not is_declared_pure(helper.scope.node):
            # The analysis found it pure; the entry's own copy says so.
            prefix = F.Prefix(
                ("pure " + str(prefix)) if prefix is not None else "pure"
            )
        header.items = (
            prefix,
            F.Name(self.interface.helper_names[qualified]),
            *statement.items[2:],
        )

        path = str(helper.scope.path)
        line = get_first_line(statement) or 1
        written = WrittenLines()
        written.add(str(header), FileLine(path, line))
        if helper.scope.requires_external:
            written.add("implicit none (external)", FileLine(path, line))
        for declaration in list_children(
            find_part(helper.scope.node, "Specification_Part")
        ):
            text = self._write_helper_declaration(declaration, helper)
            if text is not None:
                written.add(
                    text, FileLine(path, get_first_line(declaration) or line)
                )

        execution = self.rewrite(helper.execution, helper)
        written.add_lines(
            str(execution).split("\n"), map_printed_lines(execution, path, line)
        )
        written.add(
            "end function"
            if kind_of(statement) == "Function_Stmt"
            else "end subroutine",
            FileLine(
                path, get_first_line(helper.scope.node.content[-1]) or line
            ),
        )
        return written

    def _write_helper_declaration(
        self, declaration: Base, helper: Routine
    ) -> str | None:
        """
        Write a declaration of a helper as its copy states it.

        Returns None for one that the copy does without: IMPLICIT, a comment,
        a USE, and a declaration of nothing but constants that the entry
        declares or is given. Keep CONTIGUOUS statements with the declarations.
        Reject other statements, types or attributes that an Entry cannot take.
        """
        if kind_of(declaration) in {"Implicit_Part", "Comment", "Use_Stmt"}:
            # Original imported constants are resolved below.
            # An unused intrinsic IEEE import does not move its caller's guards.
            return None

        if kind_of(declaration) == "Contiguous_Stmt":
            return str(declaration)

        if kind_of(declaration) != "Type_Declaration_Stmt":
            raise CompilationError(
                "unsupported inline numerical helper specification: "
                + kind_of(declaration)
            )

        _dtype, attributes, entities = declaration.items
        captures = self.interface.captures

        # A constant that the entry declares or is given is no longer the
        # helper's own.
        retained = [
            entity
            for entity in list_children(entities)
            if (
                root := helper.scope.bindings[str(entity.items[0]).lower()].root
            )
            not in self.interface.constants.names
            and not (
                root in captures and "parameter" in captures[root].attributes
            )
        ]
        if not retained:
            return None

        entities = copy.copy(entities)
        entities.items = tuple(retained)
        own = [
            helper.scope.bindings[str(entity.items[0]).lower()]
            for entity in list_children(entities)
        ]
        if any(id(binding) in self.interface.helper_lowers for binding in own):
            attributes, entities.items = self._declare_from_one(
                attributes, retained, own
            )

        if any(binding.attributes & (LASTING | UNCERTAIN) for binding in own):
            raise CompilationError(
                "inline numerical helper storage association is unsupported"
            )

        # A helper's own variables are not passed to the entry: a LOGICAL of any
        # kind is a flag in it.
        if any(
            (binding.dtype, binding.kind) not in NUMERIC_TYPES | LOGICAL_TYPES
            for binding in own
        ):
            raise CompilationError(
                "unsupported inline numerical helper declaration type"
            )

        if any(
            binding.make_signature()[:2] != own[0].make_signature()[:2]
            for binding in own
        ):
            raise CompilationError(
                "inline numerical helper declaration has inconsistent type"
            )

        updated = copy.copy(declaration)
        updated.items = (
            F.Intrinsic_Type_Spec(write_type_spec(own[0])),
            self.rewrite(attributes, helper),
            self.rewrite(entities, helper),
        )
        return str(updated)

    def _declare_from_one(
        self,
        attributes: Base | None,
        entities: Sequence[Base],
        own: Sequence[Binding],
    ) -> tuple[Base | None, tuple[Base, ...]]:
        """
        Declare from one the array dummy arguments with lower bounds of one
        declaration of a helper.

        ``entities`` are what the declaration declares and ``own`` their
        bindings. Returns the attributes and the entities of the new
        declaration: ``real(8) :: arr(0:)`` becomes ``real(8) :: arr(:)``. A
        DIMENSION attribute gives its shape to each entity, which then says it
        itself.
        """
        shared = find_dimension(attributes)
        rebased: list[Base] = []
        for entity, binding in zip(entities, own, strict=True):
            if id(binding) in self.interface.helper_lowers:
                entity = copy.copy(entity)
                entity.items = (
                    entity.items[0],
                    F.Array_Spec(",".join(":" * binding.rank)),
                    *entity.items[2:],
                )
            elif entity.items[1] is None and shared is not None:
                entity = copy.copy(entity)
                entity.items = (
                    entity.items[0],
                    find_entity_shape(entity, shared),
                    *entity.items[2:],
                )
            elif entity.items[1] is None and binding.rank:
                raise CompilationError(
                    "inline helper array declaration is not understood"
                )
            rebased.append(entity)

        if shared is not None:
            # The other attributes stay as they were parsed: CONTIGUOUS is none
            # the older standard knows.
            kept = [
                item for item in list_children(attributes) if item is not shared
            ]
            attributes = copy.copy(attributes) if kept else None
            if attributes is not None:
                attributes.items = tuple(kept)
        return attributes, tuple(rebased)

    def _rewrite_assignment(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite an assignment to a stored LOGICAL word, and one of whole
        sections in the entry's routine.

        The first becomes the IF construct that stores the word. The second,
        such as ``a(:, i) = b(i)``, becomes loops over the sections.
        """
        word = self.find_stored_word(value.items[0], owner)
        if word is not None:
            # A LOGICAL field is stored as the word that is true or false.
            return _Text(
                _write_store(self.rewrite(value.items[2], owner), word)
            )

        if owner is not self.routine:
            return None

        target = value.items[0]
        base = target.items[0] if kind_of(target) == "Part_Ref" else target
        target_binding = self.analysis._find_binding(owner.scope, base)
        bounded = kind_of(target) == "Part_Ref" and any(
            kind_of(index) == "Subscript_Triplet" and not is_whole_axis(index)
            for index in list_children(target.items[1])
        )
        if bounded or (
            target_binding and target_binding.root in self.interface.private
        ):
            return None

        expanded = expand_full_sections(
            self.analysis,
            self.routine,
            value,
            self.section_variables,
            self.section_guards,
            self.scopes,
        )
        return None if expanded is None else self.rewrite(expanded, owner)

    def _rewrite_if_stmt(self, value: Base, owner: Routine) -> object:
        """
        Rewrite an IF statement, as an IF construct where its action becomes
        several statements.
        """
        # An action that takes several statements, such as the loop a whole
        # section becomes, needs the construct.
        action = self.rewrite(value.items[1], owner)
        if isinstance(action, _Text) or (
            isinstance(action, Base) and hasattr(action, "content")
        ):
            return _Text(
                f"IF ({self.rewrite(value.items[0], owner)}) THEN\n{action.tofortran('  ')}\nEND IF"
            )

        result = copy.copy(value)
        result.items = (self.rewrite(value.items[0], owner), action)
        return result

    def _rewrite_call(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite a call of a helper to call the helper's copy.

        A stored LOGICAL word that the call may change goes through a flag.
        For a LOGICAL array ``mask`` and a helper ``toggle`` whose dummy
        argument is INTENT(INOUT), ``call toggle(mask(i))`` becomes:

            fort_region_flag_0 = (mask((i) - fort_region_lb_mask_1 + 1) /= 0)
            CALL fort_helper_0(fort_region_flag_0)
            IF (fort_region_flag_0) THEN
              mask((i) - fort_region_lb_mask_1 + 1) = 1
            ELSE
              mask((i) - fort_region_lb_mask_1 + 1) = 0
            END IF

        The first statement is left out for an INTENT(OUT) dummy argument.
        Returns None for a call of anything but a helper.
        """
        helper, actuals = resolve_helper_actuals(self.analysis, owner, value)
        if helper is None:
            return None

        # The flags, by the ``id`` of the actual argument each stands for.
        flags: dict[int, _Flag] = {}
        for dummy, actual in zip(helper.arguments, actuals, strict=False):
            word = (
                self.find_stored_word(actual, owner)
                if actual is not None
                else None
            )
            declared = helper.scope.bindings.get(dummy)
            if word is not None and (
                declared is None or declared.intent != "in"
            ):
                flags[id(actual)] = _Flag(
                    self._make_flag_name(),
                    word,
                    declared.intent
                    if declared is not None and declared.intent
                    else "inout",
                )
                self.flag_variables.append(flags[id(actual)].name)

        if not flags:
            return self._rewrite_helper_call(value, helper, owner)

        def rewrite_argument(item: Base) -> object:
            # A flag stands for the field, whether the call hands it in its
            # place or with the dummy argument's keyword.
            if (
                kind_of(item) == "Actual_Arg_Spec"
                and id(item.items[1]) in flags
            ):
                spec = copy.copy(item)
                spec.items = (
                    item.items[0],
                    F.Name(flags[id(item.items[1])].name),
                )
                return spec

            return (
                F.Name(flags[id(item)].name)
                if id(item) in flags
                else self.rewrite(item, owner)
            )

        # The call may change a LOGICAL field: it is given a flag of its own,
        # which holds the field's value before the call unless the call only
        # sets it, and whose value the field takes after.
        arguments = copy.copy(value.items[1])
        arguments.items = tuple(
            rewrite_argument(item) for item in value.items[1].items
        )
        call = copy.copy(value)
        call.items = (
            F.Name(self.interface.helper_names[helper.qualified]),
            arguments,
            *value.items[2:],
        )
        return _Text(
            "\n".join(
                [
                    *(
                        f"{flag.name} = ({flag.word} /= 0)"
                        for flag in flags.values()
                        if flag.intent != "out"
                    ),
                    str(call),
                    *(
                        _write_store(flag.name, flag.word)
                        for flag in flags.values()
                    ),
                ]
            )
        )

    def _make_flag_name(self) -> str:
        """
        Make a name for the next flag that no name of the entry nests or their
        helpers is, such as ``fort_region_flag_0``.
        """
        number = len(self.flag_variables)
        while (
            name := _FLAG_PREFIX + str(number)
        ) in self.interface.occupied or name in self.flag_variables:
            number += 1
        return name

    def _rewrite_helper_call(
        self, value: Base, helper: Routine, owner: Routine
    ) -> Base:
        """
        Rewrite a call or a reference of a helper to name the helper's copy.

        The entry holds the copy under a name of its own, such as
        ``fort_helper_0``.
        """
        result = copy.copy(value)
        result.items = (
            F.Name(self.interface.helper_names[helper.qualified]),
            self.rewrite(value.items[1], owner),
            *value.items[2:],
        )
        return result

    def _rewrite_helper_reference(
        self, value: Base, owner: Routine
    ) -> object | None:
        """
        Rewrite a reference of a helper function to name its Embedded helper,
        and `ieee_is_nan(x=...)` as `_rewrite_nan_test` does.
        """
        helper, _ = resolve_helper_actuals(self.analysis, owner, value)
        if helper is None:
            return self._rewrite_nan_test(value, owner)
        return self._rewrite_helper_call(value, helper, owner)

    def _rewrite_nan_test(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite `ieee_is_nan(x)` of the module IEEE_ARITHMETIC as
        `((x) /= (x))`, the comparison that only a NaN fails.

        The module is the intrinsic one, or a source module that stands in for
        it where the compiler has none.
        Returns None for a reference of anything else.
        """
        argument = find_sole_actual(get_argument_list(value), "x")
        if get_reference_name(value) != "ieee_is_nan" or argument is None:
            return None

        found = self.analysis._list_candidates(
            find_source_scope(self.analysis, value, owner.scope),
            get_designator(value),
        )
        if not found or not all(
            item.removeprefix("$intrinsic::").startswith("ieee_arithmetic::")
            for item in found
        ):
            return None

        operand = str(self.rewrite(argument, owner))
        return parse_alone(F.Expr, f"(({operand}) /= ({operand}))")

    def _rewrite_data_ref(self, value: Base, owner: Routine) -> object:
        """
        Rewrite a reference of a field of an object by the capture that the
        entry has for the field.

        The field goes by its name in the entry, such as
        ``fort_region_field_3``, with its subscripts counted from one. A
        LOGICAL field of an element of a list is read as whether its stored
        word is not zero. Raises an error for a field that is no capture.
        """
        access = find_component_access(
            self.analysis,
            find_source_scope(self.analysis, value, owner.scope),
            value,
        )

        # The rewriter calls this for a ``Data_Ref``, which is a component
        # reference.
        assert access is not None
        binding = access.binding
        if binding.root not in self.interface.captures:
            raise CompilationError(
                "inline field is not a proved original capture"
            )

        name = self.interface.capture_names[binding.root]
        if not access.indices:
            return F.Name(name)

        element = _write_reference(
            name, self.rewrite_indices(name, access.indices, owner)
        )
        return (
            _build_truth(element)
            if is_logical_field(binding)
            else parse_alone(F.Part_Ref, element)
        )

    def _keep(self, value: Base, owner: Routine) -> object:
        return value

    def _copy(self, value: Base, owner: Routine) -> object:
        return copy.copy(value)

    def _rewrite_second_item(self, value: Base, owner: Routine) -> object:
        """
        Rewrite the second part of a node of two parts whose first is syntax.

        The first part is the keyword of an argument, or the DO of a loop's
        statement.
        """
        result = copy.copy(value)
        result.items = (value.items[0], self.rewrite(value.items[1], owner))
        return result

    def _rewrite_intrinsic(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite a reference of an intrinsic function that an entry writes
        differently.

        MIN and MAX of more than two operands take two at a time:
        ``max(a, b, c)`` becomes ``MAX(MAX(a, b), c)``. LBOUND, UBOUND and SIZE
        are answered by ``_rewrite_inquiry``. Raises an error where a routine of
        the source has the name of the intrinsic function.
        """
        intrinsic = str(value.items[0]).lower()
        if is_intrinsic_shadowed(self.analysis, owner, intrinsic):
            raise CompilationError(
                "inline numerical intrinsic is shadowed: " + intrinsic
            )

        if (
            intrinsic in FOLDED_INTRINSICS
            and len(list_children(value.items[1])) > 2
        ):
            # One operand after another with the result so far, as the native
            # compiler takes them.
            operands = [
                str(self.rewrite(item, owner))
                for item in list_children(value.items[1])
            ]
            folded = operands[0]
            for operand in operands[1:]:
                folded = f"{intrinsic.upper()}({folded}, {operand})"
            return parse_alone(F.Intrinsic_Function_Reference, folded)

        return (
            self._rewrite_inquiry(value, owner, intrinsic)
            if intrinsic in ARRAY_INQUIRIES
            else None
        )

    def _rewrite_inquiry(
        self, value: Base, owner: Routine, intrinsic: str
    ) -> object:
        """
        Rewrite LBOUND, UBOUND or SIZE of a captured array by the bounds and
        the extents the entry is given.

        For an array ``a`` that the entry has under the same name,
        ``lbound(a, 1)`` becomes ``fort_region_lb_a_1``, ``ubound(a, 1)``
        becomes ``(fort_region_lb_a_1 + (SIZE(a, 1) - 1))``, and SIZE stays.
        An inquiry about an array of derived type is answered from one of the
        array's fields that the entry is given.
        """
        captures, names = self.interface.captures, self.interface.capture_names
        arguments = list_children(value.items[1])
        original_array = (
            self.analysis._find_binding(
                find_source_scope(self.analysis, arguments[0], owner.scope),
                arguments[0],
            )
            if arguments and kind_of(arguments[0]) in {"Name", "Data_Ref"}
            else None
        )
        if original_array is not None and is_element_count(
            original_array, arguments[0]
        ):
            # Every element field has the shape of its array of derived type,
            # after a vector field's own axis.
            # Prefer a scalar element field when one is present.
            fields = {
                name: captures[root]
                for root, name in names.items()
                if "element_field" in captures[root].attributes
                and captures[root].component_object.root == original_array.root
            }
            if not fields:
                raise CompilationError(
                    "SIZE of an array of derived type needs one of its fields in the entry nests"
                )

            name = min(fields, key=lambda name: (fields[name].rank, name))
            field_rank = fields[name].rank
            is_vector = "vector_field" in fields[name].attributes
            offset = 1 if is_vector else 0
            if intrinsic == "size" and len(arguments) == 1:
                if not is_vector:
                    return parse_alone(
                        F.Intrinsic_Function_Reference, f"SIZE({name})"
                    )
                if original_array.rank == 1:
                    return parse_alone(
                        F.Intrinsic_Function_Reference, f"SIZE({name},2)"
                    )
                return parse_alone(
                    F.Parenthesis, f"(SIZE({name}) / SIZE({name},1))"
                )

            axis = offset + int(str(arguments[1]).strip())
            if intrinsic == "size":
                return parse_alone(
                    F.Intrinsic_Function_Reference,
                    f"SIZE({name})"
                    if field_rank == 1
                    else f"SIZE({name},{axis})",
                )

            # The field is given the bounds of its array along that axis.
            lower = self.interface.lowers[name, axis]
            return (
                F.Name(lower)
                if intrinsic == "lbound"
                else _build_last_index(lower, name, axis)
            )

        if (
            original_array is None
            or original_array.root not in captures
            or not original_array.rank
        ):
            raise CompilationError(
                "inline array inquiry requires an original array descriptor"
            )

        if (
            owner is not self.routine
            and original_array is owner.scope.bindings.get(original_array.name)
            and not is_same_named(
                self.analysis,
                self.routine,
                owner,
                original_array.name,
                self.bodies,
            )
        ):
            # The dummy of a helper has the descriptor of whatever it is handed.
            raise CompilationError(
                "inline array inquiry of a helper's dummy needs the array of that name"
            )

        name = names[original_array.root]
        if intrinsic == "size":
            # Full-layout shape is unchanged by coordinate rebasing.
            result = copy.copy(value)
            actuals = copy.copy(value.items[1])
            actuals.items = (F.Name(name), *self.rewrite(arguments[1:], owner))
            result.items = (value.items[0], actuals)
            return result

        if (
            len(arguments) != 2
            or kind_of(arguments[1]) != "Int_Literal_Constant"
        ):
            raise CompilationError(
                "inline bounds inquiries require a constant scalar DIM"
            )

        axis = int(str(arguments[1]).split("_")[0])
        if (name, axis) not in self.interface.lowers:
            raise CompilationError(
                "inline bounds inquiry DIM is outside the original rank"
            )

        lower = self.interface.lowers[name, axis]
        return (
            F.Name(lower)
            if intrinsic == "lbound"
            else _build_last_index(lower, name, axis)
        )

    def _rewrite_part_ref(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite a name with a list in parentheses: an element or a section of
        an array, or a reference of a function.

        A captured array is subscripted from one: ``b(i)`` becomes
        ``b((i) - fort_region_lb_b_1 + 1)``, and an element of a LOGICAL array
        is read as whether its stored word is not zero. An element of a
        helper's array dummy argument that declares lower bounds is shifted by
        those bounds. A reference of a helper names the helper's copy, and
        ``ieee_is_nan(x)`` of the module IEEE_ARITHMETIC becomes
        ``((x) /= (x))``.
        """
        helper, _ = resolve_helper_actuals(self.analysis, owner, value)
        if helper is not None:
            return self._rewrite_helper_call(value, helper, owner)

        interface = self.interface
        binding = self.analysis._find_binding(owner.scope, value.items[0])

        # A dummy argument or another variable of a helper's own is the
        # helper's, whatever array of the entry nests goes by the same name.
        captured_array = (
            binding is not None
            and binding.root in interface.captures
            and binding.rank
            and not (
                owner is not self.routine
                and binding is owner.scope.bindings.get(binding.name)
            )
        )

        # An array that the entry or the helper declares for itself.
        own_array = (
            binding is not None
            and binding.rank
            and (
                binding.root in interface.private
                or binding.root in interface.constants.names
                or binding is owner.scope.bindings.get(binding.name)
            )
        )

        # What is left may be a reference of an intrinsic function.
        if not captured_array and not own_array:
            name = str(value.items[0]).lower()
            nan_test = self._rewrite_nan_test(value, owner)
            if nan_test is not None:
                return nan_test

            if is_intrinsic_shadowed(self.analysis, owner, name):
                raise CompilationError(
                    "inline numerical intrinsic is shadowed: " + name
                )

        if captured_array:
            # A captured array is one of a binding.
            assert binding is not None
            name = interface.capture_names[binding.root]
            indices = list_children(value.items[1])
            element = _write_reference(
                name, self.rewrite_indices(name, indices, owner)
            )
            if not has_logical_words(binding):
                return parse_alone(F.Part_Ref, element)

            if any(kind_of(index) == "Subscript_Triplet" for index in indices):
                raise CompilationError(
                    "a LOGICAL array is read by its elements: " + binding.root
                )

            return _build_truth(element)

        if binding is not None and id(binding) in interface.helper_lowers:
            indices = list_children(value.items[1])
            if len(indices) != binding.rank or any(
                kind_of(index) == "Subscript_Triplet" for index in indices
            ):
                raise CompilationError(ELEMENT_REFERENCES)

            rendered = [
                f"({self.rewrite(index, owner)}) - ({lower}) + 1"
                for index, lower in zip(
                    indices, interface.helper_lowers[id(binding)], strict=True
                )
            ]
            return parse_alone(
                F.Part_Ref, _write_reference(str(value.items[0]), rendered)
            )
        return None

    def _rewrite_name(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite a name that means something else in the entry: a named
        constant, or the name of a helper function inside the function.

        A named constant becomes the entry's own constant, such as
        ``fort_region_constant_0``, or the capture that the entry is given for
        it. A default INTEGER constant that is neither becomes its value, and
        so does a kind of an intrinsic module, such as ``real32``. The name of
        a helper function without a RESULT clause, which stands for its
        result, becomes the name of its embedded helper, such as
        ``fort_helper_0``.
        """
        # In the entry's own function, its name is the result variable, a
        # scalar like any other.
        statement = (
            find_part(owner.scope.node, "Function_Stmt")
            if owner is not self.routine
            else None
        )
        if (
            statement is not None
            and not has_result_clause(statement)
            and str(value).lower() == get_routine_name(statement)
        ):
            return F.Name(self.interface.helper_names[owner.qualified])

        binding = self.analysis._find_binding(owner.scope, value)
        if binding is None and owner.scope.kinds.has_constant(
            str(value).lower()
        ):
            # A kind of an intrinsic module (``real32``): the entry's own
            # module has no USE that names it.
            return F.Int_Literal_Constant(
                str(owner.scope.evaluate_constant(value))
            )

        if not binding or "parameter" not in binding.attributes:
            return None

        if binding.root in self.interface.constants.names:
            return F.Name(self.interface.constants.names[binding.root])

        if binding.root in self.interface.captures:
            return F.Name(self.interface.capture_names[binding.root])

        if (
            owner is not self.routine
            and binding is owner.scope.bindings.get(binding.name)
        ) or binding.dtype == "real":
            return copy.copy(value)

        # Resolve kinds/constants in the original lexical scope; a new
        # module cannot silently acquire an imported value of the same name.
        if (binding.dtype, binding.kind) != DEFAULT_INTEGER:
            raise CompilationError(
                "inline numerical constants currently require default INTEGER"
            )

        return evaluate_integer_constant(owner.scope, value)

    def _rewrite_literal(self, value: Base, owner: Routine) -> object | None:
        """
        Rewrite the kind of a literal as a number: ``1.0_rp`` becomes
        ``1.0_8`` where ``rp`` is 8.
        """
        digits, selector = value.items
        if selector is None:
            return None

        kind = (
            evaluate_integer_literal_kind(
                self.analysis.resolver, owner.scope, selector
            )
            if kind_of(value) == "Int_Literal_Constant"
            and not selector.isdigit()
            else owner.scope.evaluate_constant(selector)
        )
        result = copy.copy(value)
        result.items = (digits, str(kind))
        return result

    def _rewrite_children(self, value: Base, owner: Routine) -> object:
        """Copy a node and rewrite its parts."""
        result = copy.copy(value)
        for attribute in ("content", "items"):
            if hasattr(value, attribute):
                setattr(
                    result,
                    attribute,
                    self.rewrite(getattr(value, attribute), owner),
                )
        return result

    # What rewrites a node of each kind; a node of another kind, or one that
    # these leave (None), is copied with its parts rewritten.
    _BY_KIND: ClassVar[
        dict[str, Callable[[Rewriter, Base, Routine], object | None]]
    ] = {
        "Assignment_Stmt": _rewrite_assignment,
        "If_Stmt": _rewrite_if_stmt,
        "Call_Stmt": _rewrite_call,
        "Data_Ref": _rewrite_data_ref,
        "Comment": _keep,
        "End_Do_Stmt": _copy,
        "Actual_Arg_Spec": _rewrite_second_item,
        "Component_Spec": _rewrite_second_item,
        "Nonlabel_Do_Stmt": _rewrite_second_item,
        "Intrinsic_Function_Reference": _rewrite_intrinsic,
        "Part_Ref": _rewrite_part_ref,
        "Function_Reference": _rewrite_helper_reference,
        "Structure_Constructor": _rewrite_helper_reference,
        "Name": _rewrite_name,
        "Real_Literal_Constant": _rewrite_literal,
        "Int_Literal_Constant": _rewrite_literal,
    }
