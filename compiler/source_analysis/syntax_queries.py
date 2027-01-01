"""
What the passes ask of a parse tree, whatever the question is about.

The kinds of nodes and the sets of them that several modules name, and the
readings of a loop, a reference or a list of statements that they share.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator
from hashlib import sha256
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Intrinsic_Function_Reference,
    Name,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import find_sole_actual, pair_arguments
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    NodeOrSequence,
    collect_other_names,
    find_do_counter,
    find_part,
    find_statement_of,
    get_allocation_object,
    get_argument_list,
    get_assignment_target,
    get_construct_name,
    get_designator,
    get_left_construct_name,
    get_parent,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
    walk_nodes,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES, INTRINSICS
from compiler.source_analysis.editing import LITERAL_OR_COMMENT

DO_CONSTRUCT = "Block_Nonlabel_Do_Construct"
DO_STATEMENT = "Nonlabel_Do_Stmt"
SUBSCRIPTS = "Section_Subscript_List"

# Bounds and character lengths that can read module data on routine entry.
SPECIFICATION_EXPRESSIONS = frozenset(
    {
        "Explicit_Shape_Spec",
        "Assumed_Shape_Spec",
        "Assumed_Size_Spec",
        "Length_Selector",
        "Char_Length",
        "Char_Selector",
    }
)

# The intrinsic functions that ask about an array without reading a value of it.
_INQUIRY_ARGUMENT = {
    **{
        name: INTRINSICS[name].keywords[0]
        for name in ARRAY_INQUIRIES | {"kind"}
    },
    "shape": "source",
    "allocated": "array",
    "associated": "pointer",
    "present": "a",
    "rank": "a",
    "storage_size": "a",
    "is_contiguous": "array",
}
INQUIRIES = frozenset(_INQUIRY_ARGUMENT)

# The statements that open the parts of a construct whose own statements are
# host code.
# A BLOCK evaluates specification expressions on entry, so
# their Host access must precede the BLOCK and all its declarations.
CONSTRUCT_HEADERS = frozenset(
    {
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Associate_Stmt",
        "Select_Case_Stmt",
        "Select_Type_Stmt",
        "Block_Stmt",
        "Specification_Part",
    }
)

# Statements a PURE routine may not hold, or that act on storage beyond the
# routine's own.
IMPURE = frozenset(
    {
        "Write_Stmt",
        "Print_Stmt",
        "Read_Stmt",
        "Open_Stmt",
        "Close_Stmt",
        "Inquire_Stmt",
        "Backspace_Stmt",
        "Rewind_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Wait_Stmt",
        "Stop_Stmt",
        "Error_Stop_Stmt",
        "Pointer_Assignment_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Data_Stmt",
    }
)

# The attributes of storage that something else may reach or that an allocation
# decides.
REACHABLE = frozenset({"allocatable", "pointer", "target"})

# Those, or the attribute of storage that a routine keeps from call to call.
LASTING = REACHABLE | {"save"}

# The inquiry that says whether an array with the attribute exists.
EXISTS = {
    "allocatable": "allocated",
    "pointer": "associated",
    "optional": "present",
}

# The attributes of an array that may not be there when it is named.
ABSENT = frozenset(EXISTS)

# The statements through which control goes on outside the statements around
# them.
JUMPING = frozenset({"Return_Stmt", "Exit_Stmt", "Cycle_Stmt"})

# The statements through which control leaves the statements around them.
LEAVING = JUMPING | {"Stop_Stmt", "Error_Stop_Stmt"}

# What names the routine of a function reference: fparser reads one without
# arguments as a constructor of a type.
FUNCTION_NAMES = frozenset({"Name", "Type_Name"})

# A declared derived type, with its name.
DERIVED_TYPE = re.compile(r"(?:type|class)\s*\(\s*(\w+)\s*\)")

# The intrinsic types at the start of a **Type spec** without blanks.
_INTRINSIC = re.compile("(integer|logical|character)|real|double|complex")


def read_storage_family(type_spec: str) -> str | None:
    """
    Name the types whose variables can have storage in common.

    REAL and COMPLEX are one family, since a pointer may stand for ``z%re``.
    None for a derived type, whose components have any type.
    """
    found = _INTRINSIC.match(re.sub(r"\s", "", type_spec).lower())
    return None if found is None else found[1] or "real"


class Reachable(NamedTuple):
    """How another name can stand for a variable while a routine runs."""

    is_target: bool
    is_dummy: bool

    # Whether the variable may exist before the call.
    # A **Dummy argument** can stand for no other.
    outlives_call: bool


def may_share_storage(one: Reachable, other: Reachable) -> bool:
    """
    Tell whether two variables may be one, where neither is a pointer.

    A **Dummy argument** can stand for the other variable, or both for one of
    the caller's: ``t`` is an element of ``u`` after ``call scale(u, u(1, 1))``.
    Two variables of modules are apart.
    """
    return (
        one.is_target
        and other.is_target
        and one.outlives_call
        and other.outlives_call
        and (one.is_dummy or other.is_dummy)
    )


# The constructs and statements under which a statement runs only where a
# condition holds.
CONDITIONAL = frozenset(
    {
        "If_Construct",
        "If_Stmt",
        "Case_Construct",
        "Where_Construct",
        "Where_Stmt",
        "Forall_Construct",
        "Forall_Stmt",
        "Select_Type_Construct",
    }
)

# The statements and constructs that assign many values wherever they stand.
MANY_ASSIGNING = frozenset(
    {"Forall_Stmt", "Forall_Construct", "Where_Stmt", "Where_Construct"}
)

# What an expression of integer constants and scalars is made of.
PLAIN = frozenset(
    {
        "Name",
        "Int_Literal_Constant",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        SUBSCRIPTS,
        "str",
        "NoneType",
    }
)

# A call that may reach a routine of the sources that is not known.
OPAQUE = "$opaque"

# A call that may run an Entry and then touch its data on the host.
REENTRANT = "$reentrant"

# A call that names no known routine.
UNRESOLVED = "$unresolved"

# The first part of the names that generated code gives to what it declares.
GENERATED = "fort_"

# Names a host access block can import alongside generated locals.
HOST_C_IMPORTS = ("c_loc", "c_size_t")
HOST_RUNTIME_IMPORT = "resident"
HOST_IMPORTS = frozenset((*HOST_C_IMPORTS, HOST_RUNTIME_IMPORT))

# The most characters a Fortran name may have.
NAME_LENGTH = 63

# Blanks and line ends, which one space can stand for.
_BLANKS = re.compile(r"\s+")

# The characters of a hash that stands for a longer name or names a record.
ID_LENGTH = 16


def is_do_construct(node: Base) -> bool:
    """Tell whether a node is a DO loop, labelled or not."""
    return kind_of(node).endswith("_Do_Construct")


def leaves_inner_construct(node: Base, boundary: Base) -> bool:
    """
    Does an EXIT or CYCLE leave a construct inside ``boundary``?

    It leaves the construct it names or, unnamed, the DO loop around it.
    """
    name = get_left_construct_name(node)
    for construct in walk_ancestors(node):
        if construct is boundary:
            return False
        if name is None:
            if is_do_construct(construct):
                return True
            continue

        parts = list_children(construct)
        given = get_construct_name(parts[0]) if parts else None
        if given is not None and given.lower() == name:
            return True
    return False


def write_text_of(node: Base | str) -> str:
    """
    Write a node as Fortran text on one line, with single spaces outside
    character constants.

    ``f( x,  'a  b')`` becomes ``f( x, 'a  b')``.
    """
    text = str(node)
    pieces: list[str] = []
    cursor = 0
    for found in LITERAL_OR_COMMENT.finditer(text):
        # A comment or a directive is no constant: its blanks collapse too.
        if found.lastgroup is not None:
            continue

        pieces += [
            _BLANKS.sub(" ", text[cursor : found.start()]),
            found.group(),
        ]
        cursor = found.end()
    return "".join([*pieces, _BLANKS.sub(" ", text[cursor:])]).strip()


def normalize_text_of(node: Base) -> str:
    """
    Write a node as text that is the same however an expression is written.

    Neither case nor spaces tell two ways of writing one expression apart:
    ``A(i, J)`` and ``a( I,j )`` both give ``a(i,j)``.
    """
    return write_text_of(node).lower().replace(" ", "")


def make_short_id(text: str) -> str:
    """
    Make an id of a text: the first ``ID_LENGTH`` characters of its SHA-256.

    The id is stable while the text is.
    """
    return sha256(text.encode()).hexdigest()[:ID_LENGTH]


def read_resource_owner(root: str) -> str:
    """Read the declaring variable name from a resource such as m::obj%c."""
    return root.rsplit("::", 1)[-1].split("%", 1)[0]


def is_dummy_resource(root: str) -> bool:
    """Tell whether a dummy argument supplies the resource."""
    return root.startswith("argument::")


def make_module_alias(module: str, entity: str, resource: str) -> str:
    """
    Make a name under which a block can use a variable of a module that has no
    name where the block stands.

    For the variable ``u`` of the module ``flow`` it is ``fort_flow_u``. Where
    that is longer than a Fortran name may be, it is ``fort_`` and the short
    id of ``resource``.
    """
    alias = f"{GENERATED}{module}_{entity}"
    return (
        alias
        if len(alias) <= NAME_LENGTH
        else GENERATED + make_short_id(resource)
    )


def read_do_statement(loop: Base) -> Base:
    """Read the DO statement of a DO construct."""
    return require_part(loop, DO_STATEMENT)


def is_whole_axis(subscript: Base) -> bool:
    """Tell whether a subscript is a colon alone: all of its dimension."""
    return kind_of(subscript) == "Subscript_Triplet" and all(
        part is None for part in subscript.items
    )


def list_subscripts_of(reference: Base) -> tuple[Base, ...]:
    """
    List the subscripts of a ``Part_Ref``.

    For ``a(i, 1:n)`` they are the nodes of ``i`` and ``1:n``.
    """
    listed = reference.items[1]
    return tuple(listed.items) if kind_of(listed) == SUBSCRIPTS else (listed,)


class NamedArray(NamedTuple):
    """A name in a statement and the array that it is."""

    name: Name
    binding: Binding


def list_named_arrays(
    analysis: SourceEffects, routine: Routine, node: Base
) -> Iterator[NamedArray]:
    """
    List the names in ``node`` that are arrays the routine can name.

    The names of ``collect_other_names`` are left out: ``t`` is no array in
    ``b%t`` and in ``twice(t=1)``.
    """
    others = collect_other_names(node)
    for name in walk_nodes(node, Name):
        if id(name) in others:
            continue

        binding = analysis._find_binding(routine.scope, name)
        if binding is not None and binding.rank:
            yield NamedArray(name, binding)


def find_do_variable(statement: Base) -> str | None:
    """Read the variable of a counted DO, or None for other loops."""
    counter = find_do_counter(statement)
    return counter.name if counter else None


# What a condition that fixed scalars decide does not hold.
VARYING = frozenset(
    {
        "Part_Ref",
        "Data_Ref",
        "Function_Reference",
        "Intrinsic_Function_Reference",
        "Structure_Constructor",
        "Array_Constructor",
        "Procedure_Designator",
    }
)


def _find_scalar(target: Base) -> str | None:
    """Count only assignments to plain names."""
    return str(target).lower() if kind_of(target) == "Name" else None


def find_target_base(target: Base) -> str | None:
    """Read the first name of a target, such as p in p(i)%left."""
    return next((str(name).lower() for name in walk(target, Name)), None)


def list_assigned_names(
    nodes: Iterable[Base],
    *,
    target: Callable[[Base], str | None] | None = _find_scalar,
    loops: str | None = None,
    passed: Callable[[Base], Iterable[str]] | None = None,
) -> Iterator[str | None]:
    """
    Yield one name per assignment, keeping repeats for forwarding checks.

    Choose which targets count and what each CALL may set. With loops,
    include the variable of each matching DO construct, statement or loop
    control, yielding None where the loop does not count.
    """
    for node in nodes:
        for item in walk_nodes(node):
            kind = kind_of(item)
            if kind == "Assignment_Stmt" and target is not None:
                if (name := target(get_assignment_target(item))) is not None:
                    yield name
            elif kind == loops:
                yield find_do_variable(item)
            elif kind == "Call_Stmt" and passed is not None:
                yield from passed(item)


def collect_assigned_names(
    nodes: Iterable[Base],
    *,
    target: Callable[[Base], str | None] | None = _find_scalar,
    loops: str | None = None,
    passed: Callable[[Base], Iterable[str]] | None = None,
) -> set[str]:
    """Collect assigned names, omitting loops without a variable."""
    assigned = list_assigned_names(
        nodes, target=target, loops=loops, passed=passed
    )
    return {name for name in assigned if name is not None}


def collect_assigned_scalars(
    nodes: Iterable[Base], *, passed: bool = False
) -> set[str | None]:
    """
    Collect scalar targets and DO variables, including None for uncounted
    loops. With passed, include every name in the arguments of a CALL.
    """

    def list_passed(call: Base) -> Iterator[str]:
        for name in walk(get_argument_list(call), Name):
            yield str(name).lower()

    return set(
        list_assigned_names(
            nodes, loops=DO_CONSTRUCT, passed=list_passed if passed else None
        )
    )


def list_allocated_objects(statement: Base) -> list[Base]:
    """List ALLOCATE targets, including those taking their shape from SOURCE."""
    return [
        get_allocation_object(item) if kind_of(item) == "Allocation" else item
        for item in list_children(require_part(statement, "Allocation_List"))
    ]


def collect_allocation_shapes(node: Base) -> set[int]:
    """
    Collect the ids of what the ALLOCATE statements in ``node`` allocate.

    Also those of the arrays whose type and shape they copy (``MOLD=``): no
    value of either is read.
    """
    found: set[int] = set()
    for statement in walk(node, Allocate_Stmt):
        found.update(map(id, list_allocated_objects(statement)))
        options = find_part(statement, "Alloc_Opt_List")
        for option in options.items if options is not None else ():
            if str(option.items[0]).upper() == "MOLD":
                value = option.items[1]
                found.update(
                    {
                        id(value),
                        *(
                            [id(value.items[0])]
                            if kind_of(value) == "Part_Ref"
                            else []
                        ),
                    }
                )
    return found


def collect_pointer_objects(node: Base) -> set[int]:
    """
    Collect the ids of the pointers that the pointer assignments and NULLIFY
    statements in ``node`` associate anew, and of the names that designate
    them.

    No value is read through such a pointer, nor is what it pointed at used:
    ``p`` in ``p => xis`` and in ``nullify(p)``. The subscripts of a part of
    its designator are read: ``va`` in ``hs(va(2))%a => xis``.
    """
    objects = [
        *(
            statement.items[0]
            for statement in walk(node, Pointer_Assignment_Stmt)
        ),
        *(
            item
            for statement in walk(node, Nullify_Stmt)
            for item in statement.items[1].items
        ),
    ]
    return {
        id(node)
        for item in objects
        for part in (
            item.items
            if kind_of(item) in {"Data_Ref", "Data_Pointer_Object"}
            else (item,)
        )
        for node in (
            (item, part, part.items[0])
            if kind_of(part) == "Part_Ref"
            else (item, part)
        )
    }


def find_allocation_test(condition: Base) -> Base | None:
    """Find the array tested by ALLOCATED alone, including a keyword."""
    test = unwrap_parentheses(condition)
    if (
        kind_of(test) != "Intrinsic_Function_Reference"
        or get_reference_name(test) != "allocated"
    ):
        return None
    return find_sole_actual(
        get_argument_list(test), _INQUIRY_ARGUMENT["allocated"]
    )


def collect_inquired_arguments(
    node: NodeOrSequence,
    inquiries: Collection[str] = INQUIRIES,
    *,
    find_binding: Callable[[Base], Binding | None] | None = None,
) -> set[int]:
    """
    Collect the ids of the first arguments of the inquiry functions in
    ``node``, of those named in ``inquiries``.

    They are asked about, not read: ``a`` in ``size(a, 1)``. Where ``size``
    names an array, its subscripts are reads.
    """
    return {
        id(value)
        for reference in walk_nodes(node, Intrinsic_Function_Reference)
        if (name := get_reference_name(reference)) in inquiries
        if find_binding is None
        or (binding := find_binding(get_designator(reference))) is None
        or not binding.rank
        for value, dummy in pair_arguments(
            (_INQUIRY_ARGUMENT[name],), list_actual_arguments(reference)
        ).actuals
        if dummy is not None
    }


# The statements that stand inside a construct after its first: what goes before
# them goes before the construct.
_INSIDE = frozenset(
    {
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Case_Stmt",
        "End_Select_Stmt",
        "End_Do_Stmt",
        "Masked_Elsewhere_Stmt",
        "Elsewhere_Stmt",
        "End_Where_Stmt",
        "Type_Guard_Stmt",
    }
)


def find_exit_statement(node: Base) -> Base:
    """Find the statement before which the call ends the stay."""
    statement = find_statement_of(node)
    if kind_of(statement) in _INSIDE:
        statement = get_parent(statement)

    for above in walk_ancestors(statement):
        if kind_of(above) in {"Where_Construct", "Forall_Construct"}:
            statement = above

    if getattr(statement, "item", None) is None:
        return list_children(statement)[0]
    return statement
