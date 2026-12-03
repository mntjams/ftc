"""What the extraction of a region refuses, and why: the same reason in every run."""

import pytest

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import ancestors, children_of, kind_of
from compiler.scopes.resident_entries import export_resident_entries
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_uses import array_uses
from compiler.scopes.resident_values import fixed_elements

# More names than one could be first by chance: the reason names the first in alphabetical order.
NAMES = ["q", "w", "e", "r", "t", "y", "u", "o", "p", "s", "d", "f"]


def reason(tmp_path, module: str, local: str, body: str) -> str:
    """Why the nests of ``body`` in a procedure with these declarations are no entry."""
    source = tmp_path / "input.f90"
    source.write_text(f"""module m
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
""")
    (rejected,) = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )["rejected"]
    return rejected["reason"]


def test_a_reason_names_the_first_scalar_of_another_owner_in_alphabetical_order(
    tmp_path,
):
    body = (
        "do i = 1, n\n"
        + "".join(f"{name} = a(i)\n" for name in NAMES)
        + "end do"
    )
    assert (
        reason(tmp_path, "real(8) :: " + ", ".join(NAMES), "", body)
        == "inline scalar effects must remain in the original owner: m::d"
    )


def test_a_reason_names_the_first_uncertain_local_array_in_alphabetical_order(
    tmp_path,
):
    local = "real(8), volatile :: " + ", ".join(f"{name}(2)" for name in NAMES)
    body = (
        "do i = 1, n\n"
        + "".join(f"{name}(1) = a(i)\n" for name in NAMES)
        + "a(i) = "
        + " + ".join(f"{name}(1)" for name in NAMES)
        + "\nend do"
    )
    assert (
        reason(tmp_path, "", local, body)
        == "inline private array association is uncertain: m::step::d"
    )


def test_an_element_under_a_condition_counts_as_such_beside_an_equal_nest(
    tmp_path,
):
    # The second nest is written as the one under the condition in the first: what makes a reference conditional
    # is where it stands, not what an equal piece of source elsewhere is.
    source = tmp_path / "input.f90"
    source.write_text("""module m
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
    analysis = SourceEffects([source])
    routine = analysis.routines["m::step"]
    assert routine.execution is not None
    nests = tuple(
        item
        for item in children_of(routine.execution)
        if kind_of(item) == "Block_Nonlabel_Do_Construct"
    )
    elements = fixed_elements(
        analysis,
        routine,
        nests,
        array_uses(ExportFacts(analysis), routine, nests),
    )
    (references,) = elements.values()
    # The element the second nest reads unconditionally comes first, the one under the condition after it.
    assert [
        any(above is nests[1] for above in ancestors(reference))
        for reference in references
    ] == [True, False]


@pytest.mark.parametrize("bound", ["nwhile", "nk"])
def test_a_counted_loop_around_a_nest_reads_its_bounds_once(tmp_path, bound):
    # ``do k = 1, nwhile`` is no DO WHILE: the nest may change the bound, which the loop does not read again.
    body = f"""{bound} = 3
do k = 1, {bound}
do i = 1, n
{bound} = i
a(i) = a(i) + {bound}
end do
call observe(k)
end do"""
    source = tmp_path / "input.f90"
    source.write_text(f"""module m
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
""")
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    (entry,) = exported["entries"]
    assert entry["source_loop_spans"] == [[9, 12]]


def test_a_do_while_around_a_nest_asks_its_condition_again(tmp_path):
    source = tmp_path / "input.f90"
    source.write_text("""module m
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
    # The nest sets the limit that the loop around it asks for again: it stays on the host with the loop.
    exported = export_resident_entries(
        [source], ["m::step"], tmp_path / "entries"
    )
    assert not exported["entries"]
    assert [
        (item["first_line"], item["last_line"]) for item in exported["rejected"]
    ] == [(9, 16)]


# A nest that keeps two arrays of the procedure, tmp and perm, to itself: what follows must not read them.
PRIVATE_ARRAYS = """module m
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
"""


@pytest.mark.parametrize(
    ("dummies", "declarations", "after"),
    [
        # perm in the subscript of an element that is assigned.
        ("", "", "a(perm(1)) = 0"),
        # tmp in a procedure of the host that a statement calls.
        (
            "",
            "",
            "a(1) = first()\ncontains\nreal(8) function first()\nfirst = tmp(1)\nend function",
        ),
        # Any variable of the procedure in a procedure that a call hands on.
        (", callback", "external :: callback", "call apply(callback)"),
    ],
)
def test_an_array_of_the_procedure_that_what_follows_may_read_is_live(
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
        "inline private array is live after the region"
    ]


@pytest.mark.parametrize(
    "after",
    [
        "a(1) = 0",
        "if (n > 0) then\ntmp = 0\nelse\ntmp = 1\nend if\na(1) = tmp(1) + n",
    ],
)
def test_an_array_that_what_follows_sets_before_it_reads_it_is_no_longer_live(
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
