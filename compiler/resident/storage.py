"""
What the resident build changes in the declarations of an application's sources.

``keep_automatic_arrays`` gives the automatic arrays that loops use a life from
call to call; ``lend_storage`` lets the domain lend the storage of temporary
arrays; ``make_arrays_addressable`` gives the arrays a domain can bind the
TARGET attribute.
"""

from __future__ import annotations

import re
from collections.abc import (
    Callable,
    Collection,
    Container,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from hashlib import sha256
from itertools import groupby, takewhile
from textwrap import dedent
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.resolver import (
    Declared,
    Resolver,
    find_implicit_types,
    list_scope_statements,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    collect_other_names,
    find_header,
    find_part,
    find_result_type_spec,
    get_bound_routine,
    get_initial_target,
    get_item_span,
    get_parent,
    get_reference_name,
    get_result_name,
    is_variable_name,
    kind_of,
    list_children,
    list_parts,
    list_prefix_specs,
    list_written_in,
    parse_fortran,
    walk_ancestors,
    walk_nodes,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES, MODEL_INQUIRIES
from compiler.source_analysis.associate_names import find_leading_name
from compiler.source_analysis.editing import (
    OPENMP_ONLY_LINE,
    Edit,
    apply_edits,
    read_indent,
    wrap_statement,
)
from compiler.source_analysis.named_constants import (
    NO_CONSTANTS,
    IntegerConstants,
)
from compiler.source_analysis.routines import (
    LOOP,
    DeclaredAxis,
    Place,
    Rewrite,
    Routine,
    RoutinePatterns,
    TypeDeclaration,
    collect_escaping_names,
    find_entity_bounds,
    find_entity_initializer,
    find_entity_shape,
    find_line_span,
    insert_at_start,
    list_dummy_names,
    list_names_in,
    list_referenced_names,
    list_routines,
    list_type_declarations,
    read_attributed_names,
    read_declarations,
    read_entity_name,
    read_header,
    read_line_span,
    read_routine_name,
    read_separate_attributes,
)
from compiler.source_analysis.segments import read_private_names
from compiler.source_analysis.syntax_queries import FUNCTION_NAMES


class KeptArray(Place):
    """
    An automatic array of a selected routine that now lives from call to call,
    at the line of its declaration.
    """

    array: str


def write_allocation_lines(name: str, stale: str, shape: str) -> list[str]:
    """
    Write the statements that allocate a kept array with ``shape`` unless it is
    allocated and not ``stale``.

    An array that is stale is released by the domain and deallocated first.
    For ``az``, the condition ``ubound(az, 1) /= n`` and the shape ``1:n``,
    the lines are:

        if (allocated(az)) then
          if (ubound(az, 1) /= n) then
            !$fort release(az)
            deallocate(az)
          end if
        end if
        if (.not. allocated(az)) allocate(az(1:n))
    """
    return [
        f"if (allocated({name})) then",
        f"  if ({stale}) then",
        f"    !$fort release({name})",
        f"    deallocate({name})",
        "  end if",
        "end if",
        f"if (.not. allocated({name})) allocate({name}({shape}))",
    ]


# The attributes of a declaration whose arrays are no automatic arrays of their
# own routine.
_NOT_AUTOMATIC = re.compile(
    r"(?i)(allocatable|pointer|save|parameter|target|intent|optional|value)\b"
)


# The type specs of the arrays that live from call to call.
_KEPT_TYPE_SPEC = re.compile(r"(?i)(real|double\s*precision)\b")

# The type spec whose arrays may have any constant bounds and be left private.
_DOUBLE_PRECISION = re.compile(r"(?i)double\s*precision\b")


def _read_axis(axis: Base) -> DeclaredAxis:
    """
    Read the bounds of one dimension of an explicit shape or an allocation.

    For ``0:m+1`` they are ``("0", "m + 1")``, for ``n`` ``("1", "n")``.
    """
    lower, upper = axis.items
    return DeclaredAxis("1" if lower is None else str(lower), str(upper))


# The intrinsic functions that ask an array for its size.
_SIZE_INQUIRIES = ARRAY_INQUIRIES | {"c_sizeof", "shape"}


def _walk_references(node: Base, functions: Container[str]) -> Iterator[Base]:
    """
    Walk the references of the given intrinsic functions in ``node``, and what
    else has their names.

    The parser takes the newer functions for elements of an array.
    """
    for item in walk_nodes(node):
        if (
            kind_of(item) in {"Intrinsic_Function_Reference", "Part_Ref"}
            and get_reference_name(item) in functions
        ):
            yield item


# Where Fortran may ask for a constant: in the specifications of a routine, of
# its BLOCK constructs and of its internal routines, in a type spec, as in
# ``[real(size(f)) :: 1]``, and in a CASE statement.
# A KIND argument, as in ``real(n, size(f))``, and a RANK statement ask for one
# too, but are not looked for.
_CONSTANT_PLACES = {
    "Specification_Part",
    "Intrinsic_Type_Spec",
    "Derived_Type_Spec",
    "Case_Stmt",
}


def _is_named_inside(
    name: str, node: Base, scope: Routine, resolver: Resolver
) -> bool:
    """
    Tell whether a BLOCK construct, an internal routine or an interface body
    that holds ``node`` gives the lower-case ``name`` a meaning of its own, and
    not that of the routine ``scope`` around it.
    """
    inner = takewhile(
        lambda above: above is not scope.node, walk_ancestors(node)
    )
    return any(
        isinstance(resolver.find_in_scope(above, name), Declared)
        for above in inner
        if kind_of(above) in _NESTED_SCOPES
    )


def _collect_names_giving_constants(
    scope: Routine, resolver: Resolver
) -> set[str]:
    """
    Collect the lower-case names of what a routine asks for its size where
    Fortran may ask for a constant: ``f`` and ``n`` for
    ``case (size(f(1:n)))``.

    An associate name counts as the routine's name here.
    """
    return {
        name
        for place in walk_nodes(scope.node)
        if kind_of(place) in _CONSTANT_PLACES
        for reference in _walk_references(place, _SIZE_INQUIRIES)
        for name in list_names_in(reference)
        if not _is_named_inside(name, reference, scope, resolver)
    }


def _list_bounds(shape: Base) -> list[Base]:
    """List the bounds in an explicit shape: ``0`` and ``n`` for ``0:n``."""
    return [
        bound
        for axis in list_children(shape)
        for bound in list_children(axis)
        if bound is not None
    ]


def _is_left_private(
    shape: Base,
    declaration: TypeDeclaration,
    scope: Routine,
    constants: IntegerConstants,
) -> bool:
    """
    Tell whether an array with an explicit shape is left for each iteration to
    have its own, as a **Private array** of constant bounds.

    It is where every bound has a value that such an array may have. A REAL
    array without a DIMENSION attribute has to name nothing but constants whose
    values are literals too. With ``layers = 26`` and ``faces = layers + 1``,
    these are ``real :: f(layers + 1)``, ``real, dimension(faces) :: f`` and
    ``double precision :: f(faces)``, but not ``real :: f(faces)``.

    The declaration decides since the use does not show here: private arrays
    serve small arrays that one iteration uses in loops with constant ranges,
    and those that live from call to call serve large ones and any loops. One
    rule for all declarations would give some routines fewer **Entries**.
    """
    bounds = _list_bounds(shape)
    if any(constants.evaluate_bound(bound, scope) is None for bound in bounds):
        return False

    if (
        declaration.dimension is not None
        or _DOUBLE_PRECISION.match(declaration.dtype) is not None
    ):
        return True

    literals = constants.find_values(scope)
    return all(
        name in literals
        for bound in bounds
        for name in list_referenced_names(bound)
    )


def _find_automatic_arrays(
    scope: Routine, constants: IntegerConstants
) -> dict[str, list[DeclaredAxis]]:
    """
    Find the bounds of a routine's own REAL automatic arrays, by lower-case
    name.

    For ``real, dimension(n) :: f, az(0:n+1), w(3)`` they are
    ``{"f": [("1", "n")], "az": [("0", "n + 1")]}``: ``w`` is left for each
    iteration (see ``_is_left_private``). An array of a constant size that is
    not, as ``v(max(2, 3))``, counts as automatic, but not where Fortran may
    ask for its size as a constant (see ``_CONSTANT_PLACES``), as in
    ``case (size(v))``.
    Dummy arguments and a function's result are the caller's.
    """
    escaping = collect_escaping_names(scope.node)
    found: dict[str, list[DeclaredAxis]] = {}
    constant_sized: set[str] = set()
    for declaration in list_type_declarations(scope.node):
        if (
            find_line_span(declaration.statement) is None
            or not _KEPT_TYPE_SPEC.match(declaration.dtype)
            or any(map(_NOT_AUTOMATIC.match, declaration.attributes))
        ):
            continue

        for entity in declaration.entities:
            name = read_entity_name(entity)
            shape = find_entity_shape(entity, declaration.dimension)
            if (
                name in escaping
                or find_entity_initializer(entity) is not None
                or shape is None
                or kind_of(shape) != "Explicit_Shape_Spec_List"
                or _is_left_private(shape, declaration, scope, constants)
            ):
                continue

            axes = list_children(shape)
            found[name] = [_read_axis(axis) for axis in axes]
            if all(
                constants.may_be_constant(bound, scope)
                for bound in _list_bounds(shape)
            ):
                constant_sized.add(name)

    # An allocated array has no constant size.
    # Most routines have no array of constant size here and need no search.
    if constant_sized:
        for name in constant_sized & _collect_names_giving_constants(
            scope, constants.resolver
        ):
            del found[name]
    return found


# What a specification part holds whose names are not the routine's, but those
# of a module, of another routine or of components.
_WITHOUT_OWN_NAMES = {"Use_Stmt", "Interface_Block", "Derived_Type_Def"}

# The intrinsic functions that ask an array for its type or rank alone.
_TYPE_INQUIRIES = MODEL_INQUIRIES | {
    "digits",
    "maxexponent",
    "minexponent",
    "precision",
    "radix",
    "range",
    "rank",
    "storage_size",
}


def _collect_needed_names(
    scope: Routine, kept: Container[str], resolver: Resolver
) -> set[str]:
    """
    Collect the lower-case names whose values or shapes a routine's
    specification part needs when a call begins, without the bounds of the
    ``kept`` arrays.

    For ``real :: az(n), w(size(az))`` with only ``az`` kept it is ``az``,
    which has no size yet when ``w`` gets its own. ``real(kind(az))`` needs
    neither. A DATA or ASYNCHRONOUS statement may need no values either,
    but the names in it count.
    """
    # An inquiry's name may have another meaning in the routine.
    inquiries = {
        name
        for name in _TYPE_INQUIRIES
        if resolver.find_meaning(scope.chain, name) is None
    }
    needing: list[Base] = []
    for statement in list_specification_statements(scope.node):
        if kind_of(statement) in _WITHOUT_OWN_NAMES:
            continue

        if kind_of(statement) != "Type_Declaration_Stmt":
            needing.append(statement)
            continue

        dtype, attributes, _ = statement.items
        others = TypeDeclaration.read(statement).split(kept).others
        needing += [dtype, *others]
        if others:
            needing += list_children(attributes)

    needed: set[str] = set()
    for part in needing:
        # Keywords, components and what gives no more than its type.
        unread = collect_other_names(part)
        for reference in _walk_references(part, inquiries):
            unread.update(map(id, walk_nodes(reference)))

        # What ``f%kind`` asks a REAL array for is its type too.
        unread.update(
            id(find_leading_name(item))
            for item in walk_nodes(part)
            if kind_of(item) == "Data_Ref"
        )

        named = {
            str(item).lower()
            for item in walk_nodes(part)
            if is_variable_name(item, unread)
        }

        # An entity names itself where it is declared.
        if kind_of(part) == "Entity_Decl":
            named.discard(read_entity_name(part))
        needed |= named
    return needed


# The kinds of nodes that a routine's name has where it is called: the last for
# an external function with the name of an intrinsic one, as in
# ``r = scale(x, n - 1)``.
_REFERENCE_NAMES = FUNCTION_NAMES | {"Intrinsic_Name"}


def _list_naming_parts(node: Base) -> Iterator[Base]:
    """
    List the parts of a routine where its name may call it, or give it another
    name to be called by.

    These are what it and its internal routines execute, the initial values of
    their variables, components and procedure pointers, the PROCEDURE
    statements of their interfaces, and the routines that their types bind.
    """
    for routine in (node, *list_written_in(node)):
        yield from list_parts(routine, "Execution_Part")
        for item in walk_nodes(list(list_parts(routine, "Specification_Part"))):
            kind = kind_of(item)
            if kind in {
                "Initialization",
                "Component_Initialization",
                "Data_Stmt",
                "Procedure_Stmt",
            }:
                yield item
            elif kind == "Proc_Decl":
                yield get_initial_target(item)
            elif kind == "Specific_Binding":
                yield get_bound_routine(item)


def _names_itself(scope: Routine, resolver: Resolver) -> bool:
    """
    Tell whether a routine names itself where it runs, as ``call step(n - 1)``
    and ``call apply(step)`` do in ``step``, and ``r = f()`` in ``f``, or gives
    itself another name (see ``_list_naming_parts``).

    A keyword, a component and what an internal routine or a BLOCK construct
    declares may have the routine's name and another meaning. So may an
    associate name, but it counts as the routine here: the arrays stay.
    """
    # A function's name is its result where no other is given.
    name = read_routine_name(scope.node)
    if name in collect_escaping_names(scope.node):
        return False

    for part in _list_naming_parts(scope.node):
        others = collect_other_names(part)
        if any(
            kind_of(item) in _REFERENCE_NAMES
            and str(item).lower() == name
            and id(item) not in others
            and not _is_named_inside(name, item, scope, resolver)
            for item in walk_nodes(part)
        ):
            return True
    return False


def _may_run_twice_at_once(scope: Routine, resolver: Resolver) -> bool:
    """
    Tell whether a call of a routine may begin before another has ended.

    RECURSIVE, PURE and ELEMENTAL say so, and since Fortran 2018 a routine
    without them may call itself too (see ``_names_itself``). A call that
    comes back in a way that the routine's own text does not show is not found:
    through another routine, or a name that its module gives it.
    """
    prefixes = list_prefix_specs(read_header(scope.node))
    return bool(prefixes & {"recursive", "pure", "elemental"}) or _names_itself(
        scope, resolver
    )


def keep_automatic_arrays(
    text: str,
    routines: RoutinePatterns,
    constants: IntegerConstants = NO_CONSTANTS,
    threaded: Container[str] = (),
) -> tuple[str, list[KeptArray]]:
    """
    Keep the automatic arrays that the loops of the selected routines use from
    one call to the next.

    An automatic array, an array that a routine declares for itself with
    bounds known only when the routine is called, lives on the stack for one
    call. An entry binds an array by where it stands, and what it keeps of it
    on the device outlives the call: the next call, or another routine, has
    something else at that place. Such an array becomes an allocatable array
    that the routine saves and allocates with the bounds of the call, anew
    where they differ from those of the call before. The declaration

        real :: az(0:n+1)

    becomes

        REAL, allocatable, save :: az(:)

    as does ``real, dimension(0:n+1) :: az``, and these statements come to
    stand before the first of the routine:

        if (allocated(az)) then
          if (any(lbound(az) /= [integer :: 0]) .or. &
              any(ubound(az) /= [integer :: n + 1])) then
            !$fort release(az)
            deallocate(az)
          end if
        end if
        if (.not. allocated(az)) allocate(az(0:n + 1))

    An automatic array has no values when a call begins, so keeping some
    changes nothing a program may rely on. Changed are the REAL arrays that a
    loop of the routine names, or a loop of one of its internal routines
    that does not declare the name itself, and that no OpenMP directive made
    private.
    ``constants`` are the integer named constants of the sources (see
    ``named_constants.collect_integer_constants``): an array whose bounds they
    give may be left for each iteration to have its own (see
    ``_is_left_private``). Other arrays of constant size count as automatic.
    ``threaded`` are the **Threaded routines** (see
    ``threaded_routines.find_threaded_routines``).
    Returns the new text and a record per array.

    These arrays stay as they are:

    - those of a routine that may run twice at once, since each call needs its
      own: a RECURSIVE, PURE or ELEMENTAL one, or one that names itself (see
      ``_may_run_twice_at_once``), or a ``threaded`` one;
    - those that the specifications need before it (see
      ``_collect_needed_names``);
    - those of a constant size that Fortran may need as a constant (see
      ``_find_automatic_arrays``).
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    lines, changes = rewrite.lines, rewrite.edits
    records: list[KeptArray] = []
    for scope, execution in rewrite.list_routines():
        if (
            kind_of(read_header(scope.node)) == "Program_Stmt"
            or scope.qualified in threaded
            or _may_run_twice_at_once(scope, constants.resolver)
        ):
            continue

        # The names that an OpenMP directive of the routine makes private.
        first, last = read_line_span(scope.node)
        private = set().union(
            *(read_private_names(line) for line in lines[first - 1 : last])
        )

        # The names that the loops of the routine hold.
        in_loops = {
            str(name).lower()
            for loop in walk(execution)
            if kind_of(loop) == LOOP
            for name in walk(loop)
            if kind_of(name) == "Name"
        }

        # A loop of an internal routine names the arrays of its host that it
        # does not declare itself.
        for inner in list_written_in(scope.node):
            own = {*read_declarations(inner), *list_dummy_names(inner)}
            in_loops |= {
                str(name).lower()
                for loop in walk(find_part(inner, "Execution_Part") or ())
                if kind_of(loop) == LOOP
                for name in walk(loop)
                if kind_of(name) == "Name"
            } - own

        kept = {
            name: axes
            for name, axes in _find_automatic_arrays(scope, constants).items()
            if name in in_loops and name not in private
        }

        # What stays may need an array when a call begins, before the routine
        # could allocate it.
        # Such an array stays too, and may need others in turn.
        while needed := kept.keys() & _collect_needed_names(
            scope, kept, constants.resolver
        ):
            for name in needed:
                del kept[name]

        # A SAVE statement without a list already saves the kept arrays.
        saves_all = any(
            kind_of(statement) == "Save_Stmt"
            and str(statement).upper() == "SAVE"
            for statement in list_specification_statements(scope.node)
        )
        saved = ["allocatable"] if saves_all else ["allocatable", "save"]

        # The statements that allocate the kept arrays when a call begins.
        opening: list[str] = []
        for declaration in list_type_declarations(scope.node):
            others, moved = declaration.split(kept)
            if not moved:
                continue

            start, end = read_line_span(declaration.statement)
            indent = read_indent(lines[start - 1])

            declared: list[str] = []

            # A kept array has the bounds of its allocation alone.
            attributes = [
                item
                for item in declaration.attributes
                if item != str(declaration.dimension)
            ]

            for entity in moved:
                name = str(entity.items[0])
                axes = kept[name.lower()]
                declared.append(
                    declaration.write_line(
                        indent,
                        [f"{name}({', '.join(':' * len(axes))})"],
                        [*attributes, *saved],
                    )
                )

                # The type lets the bounds of one array be of several kinds.
                lower = "integer :: " + ", ".join(axis.lower for axis in axes)
                upper = "integer :: " + ", ".join(axis.upper for axis in axes)
                stale = f"any(lbound({name}) /= [{lower}]) .or. any(ubound({name}) /= [{upper}])"
                opening += [
                    f"{indent}{line}\n"
                    for line in write_allocation_lines(
                        name, stale, ", ".join(map(":".join, axes))
                    )
                ]
                records.append(
                    {
                        "routine": scope.qualified,
                        "array": name.lower(),
                        "line": start,
                    }
                )

            # What stays may ask a kept array for its type.
            if others:
                declared.append(declaration.write_line(indent, others))

            changes.append(Edit(start, end, declared))

        if opening:
            changes.append(insert_at_start(execution, lines, opening))

    return rewrite.write_result(), records


def lend_storage(text: str, temporaries: Mapping[str, Iterable[str]]) -> str:
    """
    Let the domain lend the storage of a routine's temporary arrays.

    ``temporaries`` maps a routine (``module::name``, as the export names it) to
    the names of arrays it allocates and deallocates once per call (see
    ``resident_temporaries._list_temporaries``). Allocated anew in each call,
    such an array costs a device allocation and, when it is deallocated, a wait
    for everything queued that still uses it. Lent by the domain it keeps its
    host and device storage from one call to the next while values are kept on
    the device, and is an ordinary allocation otherwise. The array becomes a
    contiguous pointer, its ALLOCATE and DEALLOCATE become calls to the domain.
    In a routine ``m::step``,

        real, allocatable :: work(:, :)
        allocate(work(n, 0:2))
        deallocate(work)

    becomes

        REAL, POINTER, CONTIGUOUS :: work(:, :)
        block
          use, intrinsic :: iso_c_binding, only: c_int64_t
          use fort_resident_application, only: resident
          call resident%work(2166367872015473488_c_int64_t, &
            [integer :: 1, 0], &
            [integer :: n, 2], work)
        end block
        block
          use, intrinsic :: iso_c_binding, only: c_int64_t
          use fort_resident_application, only: resident
          call resident%work_done(work)
        end block

    Returns the new text. Raises ``ValueError`` where a routine, or the
    declaration, the ALLOCATE or the DEALLOCATE of one of its arrays, is not in
    the text.
    """
    wanted = {
        routine.lower(): {name.lower() for name in names}
        for routine, names in temporaries.items()
    }
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    done: set[str] = set()
    for scope in list_routines(parse_fortran(text)):
        names = wanted.get(scope.qualified)
        if not names:
            continue

        # The arrays that the statements of each kind handle: each array is
        # declared, allocated and deallocated.
        handled: dict[str, set[str]] = {kind: set() for kind in _LENDERS}
        local: list[Edit] = []

        # The routine's own declarations and statements: an internal routine's
        # names are its own.
        own = [
            part
            for part in scope.node.content
            if kind_of(part) in {"Specification_Part", "Execution_Part"}
        ]
        for node in walk(own):
            kind = kind_of(node)
            if kind not in _LENDERS:
                continue

            lent = _LENDERS[kind](node, names, lines, scope.qualified)
            if lent is None:
                continue

            local.append(Edit(*get_item_span(node), [lent.text]))
            handled[kind].update(lent.names)

        if not all(found == names for found in handled.values()):
            raise ValueError(
                "The temporary arrays of "
                + scope.qualified
                + " are not where the export found them"
            )

        # Host code that takes such an array from the device first asks whether
        # it is there.
        # The routine's own statements do not ask (see
        # ``resident_temporaries._list_temporaries``), so every question is a
        # generated one.
        asked = re.compile(
            r"(?i)\ballocated(\s*\(\s*(?:"
            + "|".join(map(re.escape, sorted(names)))
            + r")\s*\))"
        )

        # The lines that the edits above replace.
        taken = {
            line for edit in local for line in range(edit.first, edit.last + 1)
        }
        for part in own:
            first, last = read_line_span(part)
            for line in range(first, last + 1):
                if line not in taken and asked.search(lines[line - 1]):
                    changes.append(
                        Edit(
                            line,
                            line,
                            [asked.sub(r"associated\1", lines[line - 1])],
                        )
                    )

        changes += local
        done.add(scope.qualified)

    if done != {routine for routine, names in wanted.items() if names}:
        raise ValueError("A routine with temporary arrays is not in its source")

    return "".join(apply_edits(lines, changes, ties_by_text=True))


class _Lent(NamedTuple):
    """
    The text that takes the place of a statement which names lent arrays, and
    the lower-case names it handles.
    """

    text: str
    names: set[str]


def _write_domain_block(indent: str, calls: Iterable[str]) -> str:
    """
    Write a BLOCK construct that makes ``calls`` to the residency domain.

    Every line begins with ``indent``; see ``lend_storage`` for an example.
    """
    body = [
        f"{indent}block",
        f"{indent}  use, intrinsic :: iso_c_binding, only: c_int64_t",
        f"{indent}  use fort_resident_application, only: resident",
        *(f"{indent}  {call}" for call in calls),
        f"{indent}end block",
    ]
    return "".join(line + "\n" for line in body)


def _read_statement_indent(node: Base, lines: Sequence[str]) -> str:
    """Read what the first line of a statement is indented by."""
    return read_indent(lines[get_item_span(node)[0] - 1])


def _lend_declaration(
    node: Base, names: Collection[str], lines: Sequence[str], _routine: str
) -> _Lent | None:
    """
    Write a declaration with the lent arrays of it as contiguous pointers.

    The arrays that are not lent keep a declaration of their own, before that
    of the lent ones. Returns None where the statement declares no lent array.
    """
    declaration = TypeDeclaration.read(node)
    others, mine = declaration.split(names)
    if not mine:
        return None

    lent = [
        item
        for item in declaration.attributes
        if item.lower() not in {"allocatable", "target"}
    ]
    indent = _read_statement_indent(node, lines)
    replacement = [declaration.write_line(indent, others)] if others else []
    replacement.append(
        declaration.write_line(indent, mine, [*lent, "POINTER", "CONTIGUOUS"])
    )
    return _Lent(
        "".join(replacement), {read_entity_name(entity) for entity in mine}
    )


def _lend_allocation(
    node: Base, names: Collection[str], lines: Sequence[str], routine: str
) -> _Lent | None:
    """
    Write the calls that ask the domain for what an ALLOCATE statement
    allocates.

    ``routine`` is the qualified name of the routine that holds the statement.
    Returns None where the statement names no lent array.
    """
    objects = [item for item in walk(node) if kind_of(item) == "Allocation"]
    if not any(str(item.items[0]).lower() in names for item in objects):
        return None

    indent = _read_statement_indent(node, lines)
    calls: list[str] = []
    for item in objects:
        name = str(item.items[0])
        bounds = [_read_axis(axis) for axis in item.items[1].items]

        # One place in the source, one piece of storage per shape it is asked
        # for.
        site = int.from_bytes(
            sha256(f"{routine}::{name.lower()}".encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        lowers = ", ".join(lower for lower, _upper in bounds)
        uppers = ", ".join(upper for _lower, upper in bounds)

        # ``_write_domain_block`` indents the line a call begins on.
        # The lines that continue the call bring their indentation with them.
        calls.append(
            dedent(f"""\
                call resident%work({site}_c_int64_t, &
                {indent}    [integer :: {lowers}], &
                {indent}    [integer :: {uppers}], {name})""")
        )

    return _Lent(
        _write_domain_block(indent, calls),
        {str(item.items[0]).lower() for item in objects},
    )


def _lend_deallocation(
    node: Base, names: Collection[str], lines: Sequence[str], _routine: str
) -> _Lent | None:
    """
    Write the calls that hand back to the domain what a DEALLOCATE statement
    frees.

    Returns None where the statement names no lent array.
    """
    listed = node.items[0]
    parts = [listed] if kind_of(listed) == "Name" else list(listed.items)
    if not any(str(item).lower() in names for item in parts):
        return None

    return _Lent(
        _write_domain_block(
            _read_statement_indent(node, lines),
            [f"call resident%work_done({item})" for item in parts],
        ),
        {str(item).lower() for item in parts},
    )


# What writes each kind of statement that names a lent array.
# Own statement list: each has a writer of its own.
_LENDERS: dict[
    str, Callable[[Base, Collection[str], Sequence[str], str], _Lent | None]
] = {
    "Type_Declaration_Stmt": _lend_declaration,
    "Allocate_Stmt": _lend_allocation,
    "Deallocate_Stmt": _lend_deallocation,
}


# The types of the arrays that a residency domain can bind.
_BINDABLE_TYPE = re.compile(
    r"(?i)(real|double\s*precision|integer|byte|logical|type\s*\()"
)

# The scopes that own their arrays for as long as the program runs.
_LASTING_SCOPES = {"Module", "Main_Program"}

# The descriptions of routines in interface blocks.
_BODIES = {"Subroutine_Body", "Function_Body"}

# The scopes that list dummy arguments.
_WITH_DUMMIES = {"Subroutine_Subprogram", "Function_Subprogram", *_BODIES}

# What may give a name a meaning of its own within a routine.
_NESTED_SCOPES = {"Block_Construct", *_WITH_DUMMIES}

# What the variables of a specification part belong to.
# Those of a BLOCK construct belong to what holds the construct.
_OWNERS = {
    *_LASTING_SCOPES,
    *_WITH_DUMMIES,
}


# What each kind of separate statement gives the names it lists: an attribute,
# a place in an EQUIVALENCE or the storage of a Cray pointer.
_ATTRIBUTE_STATEMENTS = {
    "Allocatable_Stmt": "allocatable",
    "Cray_Pointer_Stmt": "cray pointee",
    "Dimension_Stmt": "dimension",
    "Equivalence_Stmt": "equivalence",
    "Intent_Stmt": "intent",
    "Parameter_Stmt": "parameter",
    "Pointer_Stmt": "pointer",
    "Target_Stmt": "target",
}

# What a variable that gets TARGET must not have already.
# GNU Fortran allows no TARGET in an EQUIVALENCE or on a Cray pointee.
_EXCLUDING_TARGET = {
    "cray pointee",
    "equivalence",
    "parameter",
    "pointer",
    "target",
}


class _Variable(NamedTuple):
    """
    The type of a variable, and the lower-case attributes that all statements
    of its scope give it: ``REAL`` and ``{"dimension", "intent"}``.
    """

    dtype: str
    attributes: set[str]


def _read_storage_attributes(scope: Base) -> dict[str, set[str]]:
    """
    Read the attributes that statements other than type declarations give each
    lower-case name of a scope.

    An array spec gives ``dimension``.
    For ``allocatable :: w(:)`` and ``intent(in) :: a``::

        {"w": {"allocatable", "dimension"}, "a": {"intent"}}
    """
    found: dict[str, set[str]] = {}
    for name, given in read_separate_attributes(
        list_scope_statements(scope)
    ).items():
        attributes = {
            _ATTRIBUTE_STATEMENTS[kind]
            for kind in given
            if kind in _ATTRIBUTE_STATEMENTS
        }
        if any(spec is not None for spec in given.values()):
            attributes.add("dimension")
        found[name] = attributes
    return found


def collect_dummy_names(scope: Base) -> set[str]:
    """Collect the lower-case names of a scope's dummy arguments."""
    if kind_of(scope) not in _WITH_DUMMIES:
        return set()
    return set(list_dummy_names(scope))


def _read_result_type(scope: Base) -> dict[str, str]:
    """
    Read the type that a function's **Header** gives its result, by name.

    ``{"c": "INTEGER"}`` for ``integer function f() result(c)``; ``{}`` for
    any other scope.
    """
    header = find_header(scope)
    spec = None if header is None else find_result_type_spec(header)
    if header is None or spec is None:
        return {}
    return {get_result_name(header): str(spec)}


def _read_variables(scope: Base) -> dict[str, _Variable]:
    """
    Read the variables that a scope declares, by lower-case name.

    One without a type declaration is there if another statement gives it an
    attribute.
    """
    separate = _read_storage_attributes(scope)
    found: dict[str, _Variable] = {}
    for declaration in list_type_declarations(scope):
        # ``INTENT(IN)`` gives ``intent``.
        inline = {
            item.split("(")[0].strip().lower()
            for item in declaration.attributes
        }

        for entity in declaration.entities:
            name = read_entity_name(entity)
            attributes = inline | separate.get(name, set())
            if find_entity_bounds(entity) is not None:
                attributes.add("dimension")
            found[name] = _Variable(declaration.dtype, attributes)

    # Only a name without a type declaration needs the types of the hosts.
    untyped = separate.keys() - found.keys()
    if untyped:
        implicit = find_implicit_types(scope)
        types = {
            name: implicit[name[0]].dtype
            for name in untyped
            if name[0] in implicit
        }
        types.update(_read_result_type(scope))
        found.update(
            (name, _Variable(types[name], separate[name]))
            for name in untyped & types.keys()
        )
    return found


def _collect_bindable_names(
    scope: Base,
    *,
    own: bool,
    required: Collection[str] | None,
    dummies: set[str],
) -> set[str]:
    """
    Collect the lower-case names of the variables declared in a scope that
    need TARGET.

    ``own`` is that of ``make_arrays_addressable``.
    """
    owner = next(
        (
            kind_of(node)
            for node in (scope, *walk_ancestors(scope))
            if kind_of(node) in _OWNERS
        ),
        None,
    )
    if owner is None:
        return set()

    is_external = kind_of(get_parent(scope)) == "Program"

    def needs_target(name: str, variable: _Variable) -> bool:
        attributes = variable.attributes
        if (
            "dimension" not in attributes
            or not _BINDABLE_TYPE.match(variable.dtype)
            or not _EXCLUDING_TARGET.isdisjoint(attributes)
        ):
            return False

        allocatable = "allocatable" in attributes
        if name in dummies:
            if required is not None and name not in required:
                return False

            # Without project information an external definition can have
            # callers with no explicit interface.
            return allocatable or (
                "intent" in attributes
                and (required is not None or not is_external)
            )

        # An interface body has no arrays of its own.
        # Its function result can bear the routine's name, which takes no
        # TARGET there.
        return (
            own
            and kind_of(scope) not in _BODIES
            and (
                allocatable
                or owner in _LASTING_SCOPES
                or (required is not None and name in required)
            )
        )

    return {
        name
        for name, variable in _read_variables(scope).items()
        if needs_target(name, variable)
    }


def collect_dummy_targets(scope: Base) -> set[str]:
    """Collect dummy arrays eligible for a new TARGET in a project."""
    dummies = collect_dummy_names(scope)
    return _collect_bindable_names(
        scope, own=False, required=dummies, dummies=dummies
    )


def _write_targets(
    declaration: TypeDeclaration, names: Collection[str]
) -> list[str]:
    """
    Write a declaration with TARGET for the variables among ``names`` only.

    For ``integer, intent(in) :: n, a(n)`` and ``a``::

        INTEGER, INTENT(IN) :: n
        INTEGER, INTENT(IN), TARGET :: a(n)
    """
    # A bound or an initial value may read a variable declared before it in
    # the statement, so the order stays.
    return [
        line
        for chosen, entities in groupby(
            declaration.entities,
            lambda entity: read_entity_name(entity) in names,
        )
        for line in wrap_statement(
            declaration.write_statement(
                entities,
                [*declaration.attributes, *(["TARGET"] if chosen else [])],
            ),
            "",
        )
    ]


def _declare_targets(scope: Base, names: Collection[str]) -> Iterator[Edit]:
    """
    Declare TARGET for variables without a type declaration.

    ``TARGET :: a`` goes before the first statement for which
    ``read_attributed_names`` gives ``a``.
    """
    pending = set(names)
    for statement in list_scope_statements(scope):
        listed = [
            name for name in read_attributed_names(statement) if name in pending
        ]
        if listed:
            pending.difference_update(listed)
            line, _ = get_item_span(statement)
            yield Edit.insert_before(
                line, wrap_statement(f"TARGET :: {', '.join(listed)}", "")
            )


def make_arrays_addressable(text: str, *, own: bool = True) -> str:
    """
    Add TARGET conservatively to one source without project binding information.

    Project preparation instead calls ``write_targets`` with the dummy arguments
    that bindings and matching interfaces require across all sources.

    Covers REAL, INTEGER and LOGICAL arrays and arrays of derived type: dummy
    arrays with INTENT or ALLOCATABLE and, where the source's ``own`` arrays
    are bound, those declared at module or main-program level and
    the allocatable arrays of routines. Components of derived types, named
    constants (PARAMETER), pointers, Cray pointees, variables in an EQUIVALENCE
    and function results in interface bodies are left alone. So are the dummy
    arguments of an external routine that are not ALLOCATABLE, since its
    callers may have no explicit interface.

    Each variable is judged alone, by its type and the attributes that all
    statements of its scope give it: ``intent(in) :: a`` says what an inline
    INTENT(IN) does. A function's **Header** or an IMPLICIT statement, of a
    host too, may give the type. An interface and the routines that conform to
    it must agree, and they share the INTENT, so TARGET for a dummy argument
    depends on nothing else but whether the routine is an external definition.

    An ordinary interface body may describe an external routine or only serve
    as a template for ``procedure(work_i)``, so every body follows the rule for
    module routines. Where the external definition stands in the same source
    without TARGET, GNU Fortran warns, or stops under a strict ``-std=`` if the
    definition comes first.

    A changed declaration is written anew, without its indentation:
    ``real, intent(inout) :: u(n)`` becomes
    ``REAL, INTENT(INOUT), TARGET :: u(n)``. One that also declares variables
    left alone is split, in source order. An array without a type
    declaration gets a ``TARGET :: a`` statement. Returns the new text.
    """
    return write_targets(text, parse_fortran(text), own=own, required=None)


def _promote_targets(
    lines: Sequence[str], scope: Base, required: set[str]
) -> Iterator[Edit]:
    """Make an OpenMP-only TARGET unconditional for a shared binding."""
    for statement in list_scope_statements(scope):
        if kind_of(statement) != "Target_Stmt":
            continue
        first, last = get_item_span(statement)
        if not OPENMP_ONLY_LINE.match(lines[first - 1]):
            continue
        specs = read_attributed_names(statement)
        names = [name for name in specs if name in required]
        if not names:
            continue

        # A dummy eligible in the ordinary source already has its shape.
        replacement = wrap_statement(f"TARGET :: {', '.join(names)}", "")
        remaining = [
            name if bounds is None else f"{name}({bounds})"
            for name, bounds in specs.items()
            if name not in required
        ]
        if remaining:
            conditional = wrap_statement(
                f"TARGET :: {', '.join(remaining)}", ""
            )
            replacement.extend("!$ " + line for line in conditional)
        yield Edit(first, last, replacement)


def read_scope_span(scope: Base) -> tuple[int, int]:
    """Match the same declaration scope in both OpenMP modes."""
    header = find_header(scope)
    return (
        get_item_span(header) if header is not None else read_line_span(scope)
    )


def write_targets(
    text: str,
    tree: Base,
    *,
    own: bool,
    required: Mapping[int, set[str]] | None,
    ordinary: Base | None = None,
) -> str:
    """Add TARGET for required arrays and eligible own arrays."""
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []

    def collect(scope: Base) -> set[str]:
        return _collect_bindable_names(
            scope,
            own=own,
            dummies=collect_dummy_names(scope),
            required=None
            if required is None
            else required.get(id(scope), set()),
        )

    # A conditional type or attribute can hide a missing TARGET in a
    # build without OpenMP.
    # Match the two declarations by header lines.
    unconditional: list[Edit] = []
    ordinary_scopes = {}
    if ordinary is not None:
        ordinary_scopes = {
            read_scope_span(body): body
            for body in map(
                get_parent, walk(ordinary, Fortran2003.Specification_Part)
            )
            if kind_of(body) in _OWNERS
        }

    # A scope can have several specification parts after a statement function.
    # Nodes compare by content, so ``id`` tells the scopes apart.
    parts = walk(tree, Fortran2003.Specification_Part)
    scopes = {id(scope): scope for scope in map(get_parent, parts)}
    for scope in scopes.values():
        bindable = collect(scope)
        common = set()
        plain = None
        if ordinary_scopes and kind_of(scope) in _OWNERS:
            plain = ordinary_scopes.get(read_scope_span(scope))
            if plain is not None:
                common = collect(plain)
                if common:
                    unconditional.extend(_promote_targets(lines, scope, common))

        separate = set()
        for declaration in list_type_declarations(scope):
            declared = {
                read_entity_name(entity) for entity in declaration.entities
            }
            chosen = bindable & declared
            bindable -= chosen
            if not chosen and common.isdisjoint(declared):
                continue

            first, last = get_item_span(declaration.statement)
            if common and OPENMP_ONLY_LINE.match(lines[first - 1]):
                # The ordinary source gives the shape in a separate
                # statement.
                # Place TARGET there in both builds.
                shared = common & declared
                separate.update(chosen & shared)
                chosen -= shared
                if shared and "target" in map(
                    str.lower, declaration.attributes
                ):
                    separate.update(shared)
                    chosen = declared - shared
                    declaration = declaration._replace(
                        attributes=[
                            attr
                            for attr in declaration.attributes
                            if attr.lower() != "target"
                        ]
                    )
                elif not chosen:
                    continue
            elif not chosen:
                continue
            changes.append(
                Edit(first, last, _write_targets(declaration, chosen))
            )

        if plain is not None:
            separate.update(bindable & common)
            bindable -= separate
            unconditional.extend(_declare_targets(plain, separate))
        changes += _declare_targets(scope, bindable)

    # Keep conditional declarations conditional, including split lines.
    for index, change in enumerate(changes):
        if OPENMP_ONLY_LINE.match(lines[change.first - 1]):
            changes[index] = change._replace(
                lines=["!$ " + line for line in change.lines]
            )

    changes.extend(unconditional)
    return "".join(apply_edits(lines, changes, ties_by_text=True))
