"""
The Fortran that a resident preparation accepts.

``find_refusals`` checks a parsed source against one list, before the first
rewrite. A form that is not on the list is refused, also one that nobody
thought of. ``docs/adr/0001-supported-fortran.md`` gives the reasons.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from fparser.two.utils import Base, BlockBase, walk

from compiler.frontend.openmp import (
    Directive,
    read_parts,
    scan_directives,
)
from compiler.frontend.resolver import (
    find_implicit_types,
    list_listed_names,
    list_specification_statements,
    read_imports,
)
from compiler.frontend.syntax import (
    ARRAY_ATTRIBUTES,
    find_dimension,
    find_entity_shape,
    find_part,
    find_statement_of,
    get_array_specs,
    get_assignment_target,
    get_item_span,
    get_module_name,
    get_parent,
    get_reference_name,
    get_source_line,
    get_specifier,
    kind_of,
    list_actual_arguments,
    list_children,
    read_entity_name,
    walk_ancestors,
)

# The kinds of nodes that accepted sources hold.
# A kind that only lists nodes of another, such as ``Entity_Decl_List``, goes
# by the kind it lists.
_ACCEPTED_KINDS = """
Ac_Implied_Do Ac_Implied_Do_Control Ac_Spec Ac_Value Access_Id Access_Spec
Access_Stmt Action_Term_Do_Construct Actual_Arg_Spec Add_Operand Alloc_Opt
Allocatable_Stmt Allocate_Object Allocate_Shape_Spec Allocate_Stmt Allocation
And_Operand Array_Constructor Array_Section Assignment_Stmt Associate_Construct
Associate_Stmt Association Assumed_Shape_Spec Assumed_Size_Spec
Asynchronous_Stmt Attr_Spec Backspace_Stmt Binary_Constant Bind_Entity
Bind_Stmt Binding_Attr Binding_Name Binding_PASS_Arg_Name Binding_Private_Stmt
Blank_Interp_Edit_Desc Block Block_Construct Block_Data Block_Data_Stmt
Block_Label_Do_Construct Block_Nonlabel_Do_Construct Block_Stmt
Bounds_Remapping Bounds_Spec Call_Stmt Case_Construct Case_Selector Case_Stmt
Case_Value_Range Char_Expr Char_Length Char_Literal_Constant Char_Selector
Close_Spec Close_Stmt Complex_Literal_Constant Component_Attr_Spec
Component_Decl Component_Initialization Component_Part Component_Spec
Connect_Spec Contains_Stmt Contiguous_Stmt Continue_Stmt Control_Edit_Desc
Cpp_Elif_Stmt Cpp_Else_Stmt Cpp_Endif_Stmt Cpp_Error_Stmt Cpp_If_Stmt
Cpp_Include_Stmt Cpp_Line_Stmt Cpp_Linemarker_Stmt Cpp_Macro_Identifier
Cpp_Macro_Stmt Cpp_Null_Stmt Cpp_Pp_Tokens Cpp_Undef_Stmt Cpp_Warning_Stmt
Cray_Pointee_Decl Cray_Pointer_Decl Cray_Pointer_Stmt Cycle_Stmt
Data_Component_Def_Stmt Data_Edit_Desc Data_Edit_Desc_C1002 Data_I_Do_Object
Data_Implied_Do Data_Pointer_Object Data_Ref Data_Stmt Data_Stmt_Object
Data_Stmt_Set Data_Stmt_Value Dealloc_Opt Deallocate_Stmt Decimal_Edit_Desc
Declaration_Type_Spec Default_Char_Expr Deferred_Shape_Spec Defined_Op
Derived_Type_Def Derived_Type_Spec Derived_Type_Stmt Digit_String
Dimension_Attr_Spec Dimension_Component_Attr_Spec Dimension_Stmt Do_Block
Do_Body Dtio_Generic_Spec Dtv_Type_Spec Dummy_Arg Dummy_Arg_Name Else_If_Stmt
Else_Stmt Elsewhere_Stmt End_Associate_Stmt End_Block_Data_Stmt End_Block_Stmt
End_Do_Stmt End_Enum_Stmt End_Forall_Stmt End_Function_Stmt End_If_Stmt
End_Interface_Stmt End_Module_Stmt End_Program_Stmt End_Select_Stmt
End_Select_Type_Stmt End_Subroutine_Stmt End_Type_Stmt End_Where_Stmt
Endfile_Stmt Entity_Decl Entity_Name Enum_Def Enum_Def_Stmt Enumerator
Enumerator_Def_Stmt Equiv_Operand Equivalence_Object Equivalence_Set
Equivalence_Stmt Error_Stop_Stmt Execution_Part Exit_Stmt Explicit_Shape_Spec
Expr Extended_Intrinsic_Op External_Name External_Stmt Flush_Spec Flush_Stmt
Forall_Construct Forall_Construct_Stmt Forall_Header Forall_Stmt
Forall_Triplet_Spec Format Format_Item Format_Item_C1002 Format_Specification
Format_Stmt Function_Body Function_Reference Function_Stmt Function_Subprogram
Generic_Binding Generic_Spec Hex_Constant Hollerith_Item If_Construct If_Stmt
If_Then_Stmt Implicit_Part Implicit_Spec Implicit_Stmt Import_Name Import_Stmt
Initialization Inner_Shared_Do_Construct Input_Item Inquire_Spec Inquire_Stmt
Int_Expr Int_Literal_Constant Intent_Attr_Spec Intent_Spec Intent_Stmt
Interface_Block Interface_Stmt Internal_Subprogram_Part
Intrinsic_Function_Reference Intrinsic_Name Intrinsic_Procedure_Name
Intrinsic_Stmt Intrinsic_Type_Spec Io_Control_Spec Io_Implied_Do
Io_Implied_Do_Control Io_Implied_Do_Object Io_Unit Kind_Selector Label
Label_Do_Stmt Language_Binding_Spec Length_Selector Letter_Spec Level_1_Expr
Level_2_Expr Level_2_Unary_Expr Level_3_Expr Level_4_Expr Level_5_Expr
Logical_Expr Logical_Literal_Constant Loop_Control Main_Program
Masked_Elsewhere_Stmt Module Module_Nature Module_Stmt Module_Subprogram_Part
Mult_Operand Name Named_Constant_Def Namelist_Group_Object Namelist_Stmt
Nonlabel_Do_Stmt Null_Init Nullify_Stmt Numeric_Expr Object_Name
Object_Name_Deferred_Shape_Spec_List_Item Octal_Constant Only Open_Stmt
Optional_Stmt Or_Operand Outer_Shared_Do_Construct Output_Item Parameter_Stmt
Parenthesis Part_Ref Pointer_Assignment_Stmt Pointer_Decl Pointer_Object
Pointer_Stmt Position_Edit_Desc Position_Spec Prefix Prefix_Spec Print_Stmt
Private_Components_Stmt Proc_Attr_Spec Proc_Component_Attr_Spec
Proc_Component_Def_Stmt Proc_Component_PASS_Arg_Name Proc_Component_Ref
Proc_Decl Procedure_Declaration_Stmt Procedure_Designator Procedure_Name
Procedure_Stmt Program Program_Stmt Protected_Stmt Read_Stmt
Real_Literal_Constant Rename Return_Stmt Rewind_Stmt Round_Edit_Desc Save_Stmt
Saved_Entity Section_Subscript Select_Case_Stmt Select_Type_Construct
Select_Type_Stmt Sequence_Stmt Sign_Edit_Desc Signed_Int_Literal_Constant
Signed_Real_Literal_Constant Specific_Binding Specification_Part Stop_Code
Stop_Stmt Structure_Constructor Subroutine_Body Subroutine_Stmt
Subroutine_Subprogram Subscript_Triplet Substring Substring_Range Suffix
Target_Entity_Decl Target_Stmt Type_Attr_Spec Type_Bound_Procedure_Part
Type_Declaration_Stmt Type_Guard_Stmt Type_Name Type_Param_Value Use_Stmt V
Value_Stmt Wait_Spec Wait_Stmt Where_Construct Where_Construct_Stmt Where_Stmt
Write_Stmt
"""
ACCEPTED = frozenset(_ACCEPTED_KINDS.split())

# Of OpenMP directives, only clauses are read (see ``_list_ordering_clauses``).
# A line that only OpenMP compiles, such as ``!$ n = 1``, is no comment here
# (see ``compiler.source_analysis.editing.replace_openmp_sentinels``).
# A BLOCK DATA unit only gives variables of COMMON blocks their first values.
# No accepted routine reads such a variable, so its COMMON is no refusal.
_UNREAD = frozenset({"Comment", "Directive", "Block_Data"})

_ROUTINES = frozenset(
    {"Subroutine_Subprogram", "Function_Subprogram", "Main_Program"}
)

# What the report calls each refused kind that has a name of its own.
_BRANCH = "a branch to a label"
_COARRAY = "a coarray"
_SEPARATE = "a separate module procedure"
_INCLUDE = "an INCLUDE line"
_COMMON = "COMMON"
_ENTRY = "an ENTRY statement"
_FINAL = "a FINAL binding"
_LATE_DATA = "DATA after an executable statement"
_RANK = "assumed rank"
_STATEMENT_FUNCTION = "a statement function"
_UNCLEAR_FUNCTION = (
    "an assignment that may define a statement function"
    " (declare its name or add IMPLICIT NONE)"
)
_VOLATILE = "VOLATILE"
REFUSED = {
    "Alt_Return_Spec": _BRANCH,
    "Arithmetic_If_Stmt": _BRANCH,
    "Assumed_Rank_Spec": _RANK,
    "Coarray_Bracket_Spec": _COARRAY,
    "Codimension_Attr_Spec": _COARRAY,
    "Common_Stmt": _COMMON,
    "Computed_Goto_Stmt": _BRANCH,
    "Critical_Construct": _COARRAY,
    "Entry_Stmt": _ENTRY,
    "Final_Binding": _FINAL,
    "Goto_Stmt": _BRANCH,
    "Include_Stmt": _INCLUDE,
    "Main_Program0": "a main program without a PROGRAM statement",
    "Select_Rank_Construct": _RANK,
    "Separate_Module_Subprogram": _SEPARATE,
    "Stmt_Function_Stmt": _STATEMENT_FUNCTION,
    "Submodule": "a submodule",
    "Volatile_Stmt": _VOLATILE,
}

# The clauses that can make a loop run in order.
# Whether they do depends on their arguments, which are not evaluated.
# Only these are refused: any other clause is accepted without a check.
_ORDERING_CLAUSES = frozenset({"if", "num_threads", "ordered"})

# These concern the whole source, also inside a **Routine**.
# The file of an INCLUDE line may hold any of these forms, or read a variable
# of a host.
# A pass that takes out the first statement of a routine could make an
# assignment unclear, so that is decided once, on the source as it is read.
_SOURCE_FORMS = frozenset(
    {
        _UNCLEAR_FUNCTION,
        _FINAL,
        _INCLUDE,
        _SEPARATE,
        REFUSED["Main_Program0"],
        REFUSED["Submodule"],
    }
)


class Refusal(NamedTuple):
    """A form that is not accepted, and its first line in the text."""

    # As a message names it: ``a branch to a label``.
    form: str

    line: int


class Refusals(NamedTuple):
    """What a source holds that is not accepted."""

    # Forms that stop a preparation, by line.
    source: tuple[Refusal, ...]

    # The first form of each refused **Routine**, by the identity of its node.
    # A routine inside a refused one is refused too.
    routines: Mapping[int, Refusal]


# The refusals of each tree read so far, by its identity.
_READ: dict[int, tuple[weakref.ref[Base], Refusals]] = {}


def find_refusals(tree: Base) -> Refusals:
    """
    Find the forms of a parsed source that are not accepted.

    A form outside every **Routine** stops the preparation, as nothing tells
    which routines it affects: ``common /shared/ c`` in a module changes what
    each routine that uses ``c`` may do.
    """
    known = _READ.get(id(tree))
    if known is not None and known[0]() is tree:
        return known[1]

    found = _read_refusals(tree)
    identity = id(tree)
    _READ[identity] = (
        weakref.ref(tree, lambda _: _READ.pop(identity, None)),
        found,
    )
    return found


def _read_refusals(tree: Base) -> Refusals:
    """Read all of a tree once (see ``find_refusals``)."""
    source = list(_list_modules_beside_program(tree))
    routines: dict[int, Refusal] = {}

    # Each routine after the one it stands in, or None.
    hosts: list[tuple[Base, Base | None]] = []

    def add(refusal: Refusal, routine: Base | None) -> None:
        """Add a refusal of the source, or the first one of a routine."""
        if routine is None or refusal.form in _SOURCE_FORMS:
            source.append(refusal)
            return

        known = routines.get(id(routine))
        if known is None or refusal.line < known.line:
            routines[id(routine)] = refusal

    pending: list[tuple[object, Base | None]] = [(tree, None)]
    while pending:
        node, routine = pending.pop()
        if isinstance(node, (tuple, list)):
            pending.extend((item, routine) for item in node)
            continue
        if not isinstance(node, Base):
            continue

        kind = kind_of(node)
        if kind in _UNREAD:
            continue

        if kind == "Interface_Block":
            # An interface body describes a **Routine** that is checked where
            # the sources define it.
            # A submodule defines that of a separate module procedure.
            source.extend(
                Refusal(form, _read_first_line(item))
                for item in walk(node)
                if (form := _name_refused_form(item, kind_of(item)))
                in {_INCLUDE, _SEPARATE}
            )
            continue

        if kind in _ROUTINES:
            hosts.append((node, routine))
            routine = node
            function = _find_statement_function(node)
            if function is not None:
                add(function, routine)

        form = _name_refused_form(node, kind)
        if form is None and kind == "Equivalence_Stmt" and routine is None:
            form = "EQUIVALENCE outside a routine"
        if form is None:
            children = list_children(node)
            pending.extend((item, routine) for item in children)
            # Only a block holds comments beside statements.
            if isinstance(node, BlockBase):
                for refusal in _list_ordering_clauses(children):
                    add(refusal, routine)
            continue

        add(Refusal(form, _read_first_line(node)), routine)

    for node, host in hosts:
        if host is not None and id(host) in routines:
            routines[id(node)] = routines[id(host)]
    return Refusals(
        tuple(sorted(source, key=lambda refusal: refusal.line)), routines
    )


def _list_modules_beside_program(tree: Base) -> Iterator[Refusal]:
    """
    List the modules of a source that holds the main program too.

    The native and the GPU executable each compile that file, so both would
    write the same module file.
    """
    units = list_children(tree)
    if not any(kind_of(unit) == "Main_Program" for unit in units):
        return

    for unit in units:
        if kind_of(unit) == "Module":
            yield Refusal(
                f"module {get_module_name(unit)} in the file of the main"
                " program (give it a file of its own)",
                _read_first_line(unit),
            )


def _name_refused_form(node: Base, kind: str) -> str | None:
    """Name the form that a node is, or None where it is accepted."""
    if kind in REFUSED:
        return REFUSED[kind]
    if kind == "Data_Stmt" and not _stands_among_declarations(node):
        return _LATE_DATA
    if _is_module_prefix(node):
        return _SEPARATE
    if kind == "Attr_Spec" and str(node).upper() == _VOLATILE:
        return _VOLATILE
    if kind == "Return_Stmt" and list_children(node)[0] is not None:
        return _BRANCH
    if kind.endswith("_Spec") and _is_branching_specifier(node):
        return _BRANCH
    if kind.removesuffix("_List") not in ACCEPTED:
        return f"an unknown form ({kind})"
    return None


def _list_ordering_clauses(nodes: Sequence[Any]) -> Iterator[Refusal]:
    """
    List the first clause of each OpenMP directive among sibling nodes that can
    make a loop run in order: ``num_threads`` of
    ``!$omp parallel do num_threads(1)``.

    A directive that cannot be read is left out: it stops the preparation (see
    ``compiler.resident.refusals.list_refused_forms``).
    """
    # A comment after a statement is no directive, so its whole line is read.
    lines = [
        get_source_line(node) if kind_of(node) == "Comment" else None
        for node in nodes
    ]
    for index, directive in scan_directives(lines):
        clause = directive and _find_ordering_clause(directive)
        if clause:
            yield Refusal(
                f"an OpenMP {clause.upper()} clause",
                _read_first_line(nodes[index]),
            )


def _find_ordering_clause(directive: Directive) -> str | None:
    """
    Find the first clause of ``_ORDERING_CLAUSES`` on a PARALLEL directive,
    combined or not, or on a DO or DO SIMD directive.

    ``!$omp task if(n > 1)`` and ``!$omp cancel parallel if(n > 1)`` are
    neither.
    """
    # Fortran also allows ``paralleldo`` and ``dosimd``.
    words = directive.words
    if words.startswith(("end", "cancel")) or not (
        words.startswith("do") or "parallel" in words
    ):
        return None

    return next(
        (
            part.word
            for part in read_parts(directive.text) or ()
            if part.word in _ORDERING_CLAUSES
        ),
        None,
    )


def _find_statement_function(routine: Base) -> Refusal | None:
    """
    Find the first statement function of a routine: ``half(x) = x/2``.

    The parser reads it as an assignment to an array element.
    It is one if the routine declares the name, but no array.
    A name that the routine does not declare may be either, unless IMPLICIT
    NONE holds or a host shows an array.
    """
    statement = next(
        (
            item
            for item in list_children(find_part(routine, "Execution_Part"))
            if kind_of(item) not in _UNREAD
        ),
        None,
    )
    if statement is None or kind_of(statement) != "Assignment_Stmt":
        return None

    target = get_assignment_target(statement)
    if kind_of(target) != "Part_Ref" or any(
        kind_of(item) != "Name" for item in list_actual_arguments(target)
    ):
        return None

    name = get_reference_name(target)
    form = _STATEMENT_FUNCTION
    is_array = _shows_array(routine, name)
    if is_array is None:
        # A statement function has a type, so IMPLICIT NONE rules it out.
        if name[0] not in find_implicit_types(routine):
            return None

        form = _UNCLEAR_FUNCTION
        hosts = (_shows_array(scope, name) for scope in walk_ancestors(routine))
        is_array = next((shown for shown in hosts if shown is not None), False)
    if is_array:
        return None
    return Refusal(form, _read_first_line(statement))


def _shows_array(scope: Base, name: str) -> bool | None:
    """
    Tell whether a scope declares a lower-case name as an array.

    A name that a USE statement lists counts as one, since a statement
    function cannot have it.
    Returns None where the scope gives the name neither a type nor a shape.
    """
    if name in list_listed_names(read_imports(scope)):
        return True

    declared = None
    for statement in list_specification_statements(scope):
        kind = kind_of(statement)
        if kind == "Type_Declaration_Stmt":
            _type, attributes, entities = statement.items
            shapes = {
                read_entity_name(entity): find_entity_shape(
                    entity, find_dimension(attributes)
                )
                for entity in list_children(entities)
            }
        elif kind in ARRAY_ATTRIBUTES or kind == "Cray_Pointer_Stmt":
            shapes = get_array_specs(statement)
        else:
            continue

        if shapes.get(name) is not None:
            return True
        if name in shapes:
            declared = False
    return declared


def _stands_among_declarations(statement: Base) -> bool:
    """
    Tell whether a statement comes before the executable ones of its scope.

    In a BLOCK, fparser puts comments and FORMAT lines between statements into
    another specification part, with the DATA statements after them.
    """
    part = get_parent(statement)
    return (
        kind_of(part) == "Specification_Part"
        and find_part(get_parent(part), "Specification_Part") is part
    )


def _is_module_prefix(node: object) -> bool:
    """Find the prefix of ``module subroutine set()``."""
    return kind_of(node) == "Prefix_Spec" and str(node).upper() == "MODULE"


def _is_branching_specifier(node: Base) -> bool:
    """
    Tell whether a specifier of an input or output statement names a label to
    go to: ``err=10``, but not the format ``fmt=10`` or ``10``.
    """
    if len(list_children(node)) != 2:
        return False

    keyword, value = get_specifier(node)
    return (
        kind_of(value) == "Label"
        and keyword is not None
        and keyword.upper() != "FMT"
    )


def _read_first_line(node: Base) -> int:
    """Read the first line of a construct, or of the statement around a node."""
    for item in walk(node):
        if getattr(item, "item", None) is not None and (
            item is node or kind_of(item) != "Comment"
        ):
            return get_item_span(item)[0]
    return get_item_span(find_statement_of(node))[0]
