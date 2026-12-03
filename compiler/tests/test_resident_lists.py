"""The lists of a table's elements: ``table(i, j)%points`` is an array of derived type like any other."""

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_lists_support import LISTS, MAIN

# both writes a field under the name of its array beside the same field of a list; firsts goes from list to
# list in a loop that is no nest; normals reads a vector field of a list.
RULES = """module rules
use lists
implicit none
contains
subroutine both(scale)
real(8), intent(in) :: scale
integer :: k
do k = 1, size(lower)
  lower(k)%ustar = scale * table(2,1)%points(k)%ustar
end do
end subroutine
subroutine firsts(u)
real(8), intent(inout) :: u(:)
integer :: i
do i = 1, 3
  u(i) = table(i,1)%points(1)%ustar
end do
end subroutine
subroutine normals(u)
real(8), intent(inout) :: u(:)
integer :: k
do k = 1, size(u)
  u(k) = table(1,1)%points(k)%pad(2)
end do
end subroutine
end module
"""


def _procedure(text, name):
    start = text.index(name)
    return text[start : text.index("end " + name.split()[0], start)]


def test_nests_over_one_list_become_entries_and_host_code_finds_the_lists_under_every_name(
    tmp_path,
):
    module, source = tmp_path / "lists.f90", tmp_path / "listing.f90"
    module.write_text(LISTS)
    source.write_text(MAIN)
    selected = (
        "lists::step",
        "lists::relax",
        "lists::shift",
        "lists::mean",
        "lists::gather",
    )
    prepared = prepare(
        ResidentProject((module, source), Selection(selected, minimum_nests=0)),
        tmp_path / "prepared",
        fortran="gfortran",
    )
    assert not prepared["selection"]["rejected"]
    # The sum over the lists is lowered for each list: the loops over the table only choose it.
    assert [
        (item["procedure"], item["variables"], item["compiled"])
        for item in prepared["reductions"]
    ] == [("lists::mean", ["n", "res"], True)]
    found = {
        finding["text"]: (finding["access"], finding["arrays"])
        for finding in prepared["audit"]
    }
    assert found == {
        "lower(2) % ustar = lower(2) % ustar + by": ("arrays", ["lower%ustar"]),
        # No entry binds a field of inner by that name: a list may be this array.
        "inner(1) % ustar = inner(1) % ustar + by": ("arrays", ["inner%ustar"]),
        "total = total + upper(3) % ustar": ("arrays", ["upper%ustar"]),
        # The condition around the sum is host code of its own, whatever the sum inside it arranges for itself.
        "IF (ANY(lower % zk == 1)) THEN": ("arrays", ["lower%zk"]),
        # Through a pointer that is no element of a table: no array stands for what it reaches.
        "box % points(2) % ustar = box % points(2) % ustar + 4 * by": (
            "publish",
            [],
        ),
    }
    spliced = next(
        (tmp_path / "prepared" / "spliced").glob("*_lists.f90")
    ).read_text()
    shift = _procedure(spliced, "subroutine shift")
    one = "table(i, 2)%points"
    block = shift[shift.index("do i = 1, 3") :]
    # The host goes from list to list; each is bound as the array it is then, if it is one that can be.
    order = [
        f"if (fort_resident) fort_resident = associated({one})",
        f"if (fort_resident) fort_resident = size({one}) > 0",
        f"if (fort_resident) fort_resident = is_contiguous({one})",
        f"resident%bind_field(c_loc({one}(lbound({one},1))%ustar), &\n"
        f"          int(storage_size({one})/8,c_size_t),size({one},kind=c_size_t),FORT_SCOPE_REAL64, &\n"
        "          .true.,origin='lists::shift::table(i, 2)%points%ustar')",
        # A list may be a part of an array that is kept in another way, which the binding ends.
        "fort_resident = resident%kept([fort_handle_fort_region_field_1])",
        "call resident_require(fort_device_run(",
        f"lbound({one},1)))",
        "call resident%publish()",
        "do k = 1, size(table(i,2)%points)",
    ]
    assert [block.index(text) for text in order] == sorted(
        block.index(text) for text in order
    )
    step = _procedure(spliced, "subroutine step")
    assert (
        "call resident%observe_field(c_loc(upper(lbound(upper, 1))%ustar), size(upper))\n      end if\n"
        "total = total + upper(3)%ustar" in step
    )
    # A statement that changes the field of a list's elements has what the domain keeps of the fields of
    # those elements come back and be forgotten: under whatever name an entry bound them, they stand there.
    for objects, statement in (
        ("lower", "lower(2)%ustar = lower(2)%ustar + by"),
        ("inner", "inner(1)%ustar = inner(1)%ustar + by"),
    ):
        taken = step.index(
            f"call resident%host_objects(.true., c_loc({objects}), &"
        )
        assert step.index(
            "call resident%host_objects(.true.)", taken
        ) < step.index(statement)
    # One through a pointer that no element of a table holds reaches what no array stands for.
    assert (
        "      if (resident%active) call resident%publish()\nbox%points(2)%ustar = box%points(2)%ustar + 4 * by"
        in step
    )
    mean = _procedure(spliced, "function mean")
    # One entry sums a short list at once, another a long one in parts: neither brings a field to the host,
    # but where the device does not run them, their statements read it on the host.
    assert (
        mean.count(
            "resident%bind_field(c_loc(table(i, j)%points(lbound(table(i, j)%points,1))%ustar), &"
        )
        == 2
    )
    assert (
        mean.count("observe_field")
        == mean.count(
            "call resident%observe_field(c_loc(table(fort_t1, fort_t2)%points("
        )
        + 1
    )
    assert (
        mean.index(
            "call resident%observe_field(c_loc(lower(lbound(lower, 1))%zk), size(lower))"
        )
        < mean.index("if (any(lower%zk == 1)) then")
        < mean.index("bind_field")
    )


def test_what_one_binding_of_a_list_does_not_cover_stays_with_the_host(
    tmp_path,
):
    module, rules = tmp_path / "lists.f90", tmp_path / "rules.f90"
    module.write_text(LISTS)
    rules.write_text(RULES)
    prepared = prepare(
        ResidentProject(
            (module, rules),
            Selection(("lists::relax", "rules::*"), minimum_nests=0),
        ),
        tmp_path / "prepared",
        fortran="gfortran",
    )
    # The list may be the array that the nest writes under its name. A loop that picks a list in every
    # iteration and holds no nest is one piece of host code.
    assert [
        (item["procedure"], item["reason"])
        for item in prepared["selection"]["rejected"]
    ] == [
        (
            "rules::both",
            "a field that the statements write may be one they use through a list: "
            "lower%ustar, table(2, 1)%points%ustar",
        ),
        (
            "rules::firsts",
            "the statements change which list they use: table(i, 1)%points",
        ),
    ]
    spliced = next(
        (tmp_path / "prepared" / "spliced").glob("*_rules.f90")
    ).read_text()
    both = _procedure(spliced, "subroutine both")
    # The field it writes comes back and is forgotten, and every list of the table it reads comes up to date.
    assert (
        both.index("call resident%host_objects(.true., c_loc(lower), &")
        < both.index(
            "call resident%observe_field(c_loc(table(fort_t1, fort_t2)%points("
        )
        < both.index("do k = 1, size(lower)")
    )
    assert "publish" not in both
    assert "fort_device_run" not in both
    # Statements that choose the list themselves have every list of the table brought up to date, once
    # around the loop they stand in.
    firsts = _procedure(spliced, "subroutine firsts")
    one = "table(fort_t1, fort_t2)%points"
    order = [
        "do fort_t2 = lbound(table, 2), ubound(table, 2)",
        f"if (associated({one})) then",
        f"if (size({one}) > 0) call resident%observe_field(c_loc({one}(lbound({one}, 1))%ustar), size({one}))",
        "do i = 1, 3",
        "u(i) = table(i,1)%points(1)%ustar",
    ]
    assert [firsts.index(text) for text in order] == sorted(
        firsts.index(text) for text in order
    )
    assert "fort_device_run" not in firsts
    # A vector field of the elements of a list is bound with its own axis, as that of a named array is.
    normals = _procedure(spliced, "subroutine normals")
    one = "table(1, 1)%points"
    assert f"extent=size({one}(lbound({one},1))%pad,kind=c_size_t))" in normals
    assert (
        f"lbound({one}(lbound({one},1))%pad,1), &\n          lbound({one},1)))"
        in normals
    )
