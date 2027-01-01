"""
What the extraction of a region refuses, and why: the same reason in every run.
"""

from copy import copy
from textwrap import dedent

import pytest
from fparser.two.Fortran2003 import Assignment_Stmt, Name
from fparser.two.utils import walk

from compiler.frontend.syntax import (
    kind_of,
    list_children,
    parse_alone,
    walk_ancestors,
)
from compiler.scopes.region_rewrite import is_element_count
from compiler.scopes.resident_entries import export_resident_entries
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_uses import collect_array_uses
from compiler.scopes.resident_values import find_fixed_elements
from compiler.source_analysis.source_effects import Binding, SourceEffects

# More names than one could be first by chance: the reason names the first in
# alphabetical order.
NAMES = ["q", "w", "e", "r", "t", "y", "u", "o", "p", "s", "d", "f"]


def read_reason(tmp_path, module: str, local: str, body: str) -> str:
    """
    Read why the nests of ``body`` are no entry.

    ``body`` stands in a routine with these declarations: ``module`` those
    of its module, ``local`` its own.
    """
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module m
            {module}
            contains
            subroutine step(a, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(n)
            integer :: i
            {local}
            {body}
            end subroutine
            end module
            """).format(module=module, local=local, body=body)
    )
    (rejected,) = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )["rejected"]
    return rejected["reason"]


def test_reason_names_first_scalar_of_another_owner_in_alphabetical_order(
    tmp_path,
):
    body = (
        "do i = 1, n\n"
        + "".join(f"{name} = a(i)\n" for name in NAMES)
        + "end do"
    )
    assert (
        read_reason(tmp_path, "real(8) :: " + ", ".join(NAMES), "", body)
        == "inline scalar effects must remain in the original owner: m::d"
    )


def test_reason_names_first_uncertain_private_array_in_alphabetical_order(
    tmp_path,
):
    local = "real(8), asynchronous :: " + ", ".join(
        f"{name}(2)" for name in NAMES
    )
    body = (
        "do i = 1, n\n"
        + "".join(f"{name}(1) = a(i)\n" for name in NAMES)
        + "a(i) = "
        + " + ".join(f"{name}(1)" for name in NAMES)
        + "\nend do"
    )
    assert (
        read_reason(tmp_path, "", local, body)
        == "inline private array association is uncertain: m::step::d"
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("size(cells)", True),
        ("size(cells, 2)", True),
        ("lbound(cells, 1)", True),
        ("ubound(cells, 2)", True),
        ("lbound(cells)", False),
        ("ubound(cells, 3)", False),
        ("size(cells, dim)", False),
        ("shape(cells)", False),
        ("cells", False),
    ],
)
def test_element_count_recognizes_only_supported_inquiries(
    expression, expected
):
    statement = parse_alone(Assignment_Stmt, f"result = {expression}")
    cells = next(name for name in walk(statement, Name) if str(name) == "cells")
    binding = Binding("cells", "m::cells", "type(cell)", None, 2)
    assert is_element_count(binding, cells) is expected


def test_element_under_condition_counts_as_such_beside_equal_nest(
    tmp_path,
):
    # The second nest is written as the one under the condition in the first:
    # what makes a reference conditional is where it stands, not what an equal
    # piece of source elsewhere is.
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module m
            contains
            subroutine step(a, v, n, flag)
            integer, intent(in) :: n
            logical, intent(in) :: flag
            real(8), intent(inout) :: a(n)
            real(8), intent(in) :: v(3)
            integer :: i, k
            do k = 1, 2
            if (flag) then
            do i = 1, n
            a(i) = v(2)
            end do
            end if
            end do
            do i = 1, n
            a(i) = v(2)
            end do
            end subroutine
            end module
            """)
    )
    analysis = SourceEffects([source])
    routine = analysis.routines["m::step"]
    assert routine.execution is not None
    nests = tuple(
        item
        for item in list_children(routine.execution)
        if kind_of(item) == "Block_Nonlabel_Do_Construct"
    )
    facts = ExportFacts(analysis)
    uses = collect_array_uses(facts, routine, nests)
    elements = find_fixed_elements(facts, routine, nests, uses)
    (references,) = elements.values()

    # The element the second nest reads unconditionally comes first, the one
    # under the condition after it.
    assert [
        any(above is nests[1] for above in walk_ancestors(reference))
        for reference in references
    ] == [True, False]

    # When the inner loop is itself the nest, the IF stands outside it.
    inner = next(
        node
        for node in walk_ancestors(references[1])
        if kind_of(node) == "Block_Nonlabel_Do_Construct"
    )
    assert find_fixed_elements(facts, routine, (inner,), uses)

    # A shallow copy holds the same statements, still inside the original.
    assert not find_fixed_elements(facts, routine, (copy(nests[1]),), uses)


@pytest.mark.parametrize("bound", ["nwhile", "nk"])
def test_counted_loop_around_nest_reads_its_bounds_once(tmp_path, bound):
    # ``do k = 1, nwhile`` is no DO WHILE: the nest may change the bound, which
    # the loop does not read again.
    body = f"""{bound} = 3
do k = 1, {bound}
do i = 1, n
{bound} = i
a(i) = a(i) + {bound}
end do
call observe(k)
end do"""
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module m
            contains
            subroutine step(a, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(n)
            integer :: i, k, {bound}
            {body}
            end subroutine
            subroutine observe(k)
            integer, intent(in) :: k
            print *, k
            end subroutine
            end module
            """).format(bound=bound, body=body)
    )
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    (entry,) = exported["entries"]
    assert entry["source_loop_spans"] == [[9, 12]]


def test_do_while_around_nest_asks_its_condition_again(tmp_path):
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module m
            contains
            subroutine step(a, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(n)
            integer :: i, k, limit
            limit = 3
            k = 0
            do while (k < limit)
            k = k + 1
            do i = 1, n
            limit = i
            a(i) = a(i) + limit
            end do
            call observe(k)
            end do
            end subroutine
            subroutine observe(k)
            integer, intent(in) :: k
            print *, k
            end subroutine
            end module
            """)
    )

    # The nest sets the limit that the loop around it asks for again: it stays
    # on the host with the loop.
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    assert not exported["entries"]
    assert [
        (item["first_line"], item["last_line"]) for item in exported["rejected"]
    ] == [(9, 16)]


# A nest that keeps two arrays of the routine, tmp and perm, to itself: what
# follows must not read them.
PRIVATE_ARRAYS = dedent("""\
    module m
    contains
    subroutine apply(f)
    interface
    subroutine f()
    end subroutine
    end interface
    call f()
    end subroutine
    subroutine step(a, n{dummies})
    integer, intent(in) :: n
    real(8), intent(inout) :: a(n)
    {declarations}
    integer :: i
    real(8) :: tmp(2)
    integer :: perm(3)
    do i = 1, n
    tmp(1) = a(i)
    perm(1) = 1
    a(i) = tmp(1) * 2 + perm(1)
    end do
    {after}
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("dummies", "declarations", "after"),
    [
        # perm in the subscript of an element that is assigned.
        ("", "", "a(perm(1)) = 0"),
        # tmp in a routine of the host that a statement calls.
        (
            "",
            "",
            dedent("""\
                a(1) = first()
                contains
                real(8) function first()
                first = tmp(1)
                end function"""),
        ),
        # Any variable of the routine in a routine that a call hands on.
        (", callback", "external :: callback", "call apply(callback)"),
    ],
)
def test_routine_array_that_may_be_read_later_is_live(
    tmp_path, dummies, declarations, after
):
    source = tmp_path / "input.f90"
    source.write_text(
        PRIVATE_ARRAYS.format(
            dummies=dummies, declarations=declarations, after=after
        )
    )
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    assert not exported["entries"]
    assert [item["reason"] for item in exported["rejected"]] == [
        "inline private array is live after the entry nests"
    ]


@pytest.mark.parametrize(
    "after",
    [
        "a(1) = 0",
        dedent("""\
            if (n > 0) then
            tmp = 0
            else
            tmp = 1
            end if
            a(1) = tmp(1) + n"""),
    ],
)
def test_array_that_what_follows_sets_before_it_reads_it_is_no_longer_live(
    tmp_path, after
):
    # Each branch of the IF sets tmp whole: what reads it afterwards reads that.
    source = tmp_path / "input.f90"
    source.write_text(
        PRIVATE_ARRAYS.format(dummies="", declarations="", after=after)
    )
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    assert len(exported["entries"]) == 1
    assert not exported["rejected"]


@pytest.mark.parametrize(
    "reference", ["bump(a(i), b(i))", "bump(y=b(i), x=a(i))"]
)
def test_function_writes_array_it_is_handed_for_writable_dummy(
    tmp_path, reference
):
    source = tmp_path / "input.f90"
    source.write_text(
        dedent(f"""\
            module m
            implicit none
            contains
            real(8) function bump(x, y)
            real(8), intent(inout) :: x
            real(8), intent(in) :: y
            x = x + y
            bump = x
            end function
            subroutine step(a, b, c, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(n), b(n), c(n)
            integer :: i
            do i = 1, n
            c(i) = {reference}
            end do
            end subroutine
            end module
            """)
    )
    analysis = SourceEffects([source])
    routine = analysis.routines["m::step"]
    nests = tuple(
        item
        for item in list_children(routine.execution)
        if kind_of(item) == "Block_Nonlabel_Do_Construct"
    )
    uses = collect_array_uses(ExportFacts(analysis), routine, nests)
    assert sorted(uses.written) == ["argument::a", "argument::c"]
