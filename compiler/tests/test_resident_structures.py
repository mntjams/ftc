"""Fields of arrays of derived type as entry resources, and writes through index values."""

from pathlib import Path

import pytest

from compiler.ir import CompilationError
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compile_resident_entry,
    export_resident_entries,
)
from compiler.scopes.resident_splice import entry_call_block
from compiler.tests.resident_application_support import required_fortran

SOURCE = """module walls
implicit none
type point
  integer :: xi, yj
  real(8) :: flux
  real(8) :: history(3)
  logical :: active
end type
type(point), allocatable :: points(:), others(:)
type(point), allocatable :: grid(:,:)
integer, allocatable :: cell(:), cells(:,:)
integer :: n
contains
subroutine correct(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  u(points(i)%xi, points(i)%yj) = u(points(i)%xi, points(i)%yj) + points(i)%flux
end do
end subroutine
subroutine relax(u)
real(8), contiguous, intent(in) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  points(i)%flux = 0.5d0*points(i)%flux + u(points(i)%xi, points(i)%yj)
end do
end subroutine
subroutine two_lists(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  points(i)%flux = u(points(i)%xi, points(i)%yj)
end do
do i = 1, size(others)
  others(i)%flux = u(others(i)%xi, others(i)%yj)
end do
do i = 1, n
  others(i)%flux = 2*others(i)%flux
end do
end subroutine
subroutine by_index(a, v)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: v(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i)) + v(i)
end do
end subroutine
subroutine shifted(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i) + 1)
end do
end subroutine
subroutine pair(a, v)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: v(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i)) + v(i)
end do
do i = 1, n
  a(cell(i) + 1) = a(cell(i) + 1) - v(i)
end do
end subroutine
subroutine mixed(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(i)
end do
end subroutine
subroutine computed(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i, k
do i = 1, n
  k = cell(i)
  a(k) = a(k) + 1
end do
end subroutine
subroutine coloured(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: c, l, k
do c = 1, 2
  do l = 1, n
    k = cells(l, c)
    a(k) = a(k) + 1
  end do
end do
end subroutine
subroutine accumulated(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i, k
k = 0
do i = 1, n
  k = k + cell(i)
  a(k) = a(k) + 1
end do
end subroutine
subroutine unsupported(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, n
  u(i, 0) = grid(i, 1)%flux
end do
do i = 1, n
  u(i, 0) = points(i)%history(2)
end do
do i = 1, n
  if (points(i)%active) u(i, 0) = 0
end do
end subroutine
end module
"""


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("structures")
    source = directory / "walls.f90"
    source.write_text(SOURCE)
    return directory, export_resident_entries(
        [source], None, directory / "exported"
    )


def entries(exported, procedure):
    return [
        entry
        for entry in exported[1]["entries"]
        if entry["procedure"] == "walls::" + procedure
    ]


def test_each_field_is_one_array_resource_with_the_shape_of_its_array(exported):
    (entry,) = entries(exported, "relax")
    resources = {item["name"]: item for item in entry["resources"]}
    assert set(resources) == {"u", "points%flux", "points%xi", "points%yj"}
    assert (
        resources["points%flux"]["type"],
        resources["points%flux"]["kind"],
        resources["points%flux"]["rank"],
    ) == (
        "real",
        8,
        1,
    )
    assert (resources["points%xi"]["type"], resources["points%xi"]["kind"]) == (
        "integer",
        4,
    )
    assert all(
        "element_field" in resources[name]["attributes"]
        for name in resources
        if name != "u"
    )
    assert entry["written_resources"] == ["walls::points%flux"]
    assert entry["structures"] == [
        {"name": "points", "resource": "walls::points", "exists": "allocated"}
    ]
    # With an empty list the nest has no iteration, and the entry nothing to bind or to launch.
    assert entry["runs"] == "(SIZE(points)) >= (1)"
    # In the entry the fields are plain arrays, and SIZE of the list is the extent of one of them.
    text = Path(entry["input_path"]).read_text()
    assert "intent(inout) :: fort_region_field_1(:)" in text
    assert "DO i = 1, SIZE(fort_region_field_1)" in text
    assert "points" not in text
    # Reading through index values is independent across iterations; the write is by the loop variable.
    assert entry["injective"] == []


def test_nests_over_different_lists_get_entries_of_their_own(exported):
    first, second = entries(exported, "two_lists")
    assert [item["structures"][0]["name"] for item in (first, second)] == [
        "points",
        "others",
    ]
    assert (
        len(first["source_loop_spans"]),
        len(second["source_loop_spans"]),
    ) == (1, 2)
    # An entry has nothing to do where none of its nests has an iteration.
    assert first["runs"] == "(SIZE(points)) >= (1)"
    assert second["runs"] == "(SIZE(others)) >= (1) .or. (n) >= (1)"


def test_fields_the_entry_cannot_represent_are_rejected_with_their_reason(
    exported,
):
    (reason,) = (
        item["reason"]
        for item in exported[1]["rejected"]
        if item["procedure"] == "walls::unsupported"
    )
    assert "one element of a rank-one array of derived type" in reason
    # A default LOGICAL field is read as the words it is stored in; a vector field is an array of two axes,
    # its own first, of which a reference may select one element.
    (kept,) = entries(exported, "unsupported")
    assert [
        (item["name"], item["rank"])
        for item in kept["resources"]
        if "%" in item["name"]
    ] == [
        ("points%active", 1),
        ("points%history", 2),
    ]


def test_a_write_through_indices_names_what_the_caller_must_check(exported):
    (scatter,) = entries(exported, "correct")
    assert scatter["injective"] == [
        {
            "resource": "argument::u",
            "array": "u",
            "loops": ["DO i = 1, SIZE(points)"],
            "indices": ["points(i) % xi", "points(i) % yj"],
            "index_resources": ["walls::points%xi", "walls::points%yj"],
            "values": [],
        }
    ]
    (plain,) = entries(exported, "by_index")
    # The answer holds while the scalars the check reads keep their values: n here.
    assert plain["injective"] == [
        {
            "resource": "argument::a",
            "array": "a",
            "loops": ["DO i = 1, n"],
            "indices": ["cell(i)"],
            "index_resources": ["walls::cell"],
            "values": ["n"],
        }
    ]
    # Every subscript tuple the array is written through is named, across the nests of an entry.
    (both,) = entries(exported, "pair")
    assert [(item["loops"], item["indices"]) for item in both["injective"]] == [
        (["DO i = 1, n"], ["cell(i)"]),
        (["DO i = 1, n"], ["cell(i) + 1"]),
    ]
    # A scalar the iteration sets once from index values, before it uses it, stands for those values.
    assert [
        (item["indices"], item["index_resources"])
        for item in entries(exported, "computed")[0]["injective"]
    ] == [(["(cell(i))"], ["walls::cell"])]
    # So does one that an inner loop sets at the top of its own iteration; the check covers the loops around it.
    assert [
        (item["loops"], item["indices"], item["values"])
        for item in entries(exported, "coloured")[0]["injective"]
    ] == [(["DO c = 1, 2", "DO l = 1, n"], ["(cells(l, c))"], ["n"])]
    # A tuple that is only read, or one that does not go through index values, cannot be checked. Nor can a
    # subscript the nest computes from what an earlier iteration left (see the rejection below).
    assert entries(exported, "shifted")[0]["injective"] == []
    assert entries(exported, "mixed")[0]["injective"] == []


def test_the_check_is_what_lets_the_scatter_run_on_the_device(
    exported, tmp_path
):
    directory, export = exported
    by_procedure = {
        entry["procedure"].split("::")[1]: entry
        for entry in export["entries"]
        if entry["procedure"] != "walls::two_lists"
    }
    plain = by_procedure["by_index"]
    with pytest.raises(CompilationError, match="Cannot parallelize"):
        compile_resident_entry(
            plain["input_path"], plain["entry"], tmp_path / "unchecked"
        )
    report = compile_resident_entry(
        plain["input_path"],
        plain["entry"],
        tmp_path / "checked",
        injective=["a"],
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )
    # The assumption covers the tuples the array is written through: a second tuple that is only read conflicts.
    shifted = by_procedure["shifted"]
    with pytest.raises(CompilationError, match="Cannot parallelize"):
        compile_resident_entry(
            shifted["input_path"],
            shifted["entry"],
            tmp_path / "shifted",
            injective=["a"],
        )
    # It makes two nests over the same iterations independent of each other: they become one region.
    pair = by_procedure["pair"]
    report = compile_resident_entry(
        pair["input_path"], pair["entry"], tmp_path / "pair", injective=["a"]
    )
    assert len(report["scoped"]["region_execution"]) == 1
    # It says nothing about a subscript that is not an index value.
    mixed = by_procedure["mixed"]
    with pytest.raises(CompilationError, match="Cannot parallelize"):
        compile_resident_entry(
            mixed["input_path"],
            mixed["entry"],
            tmp_path / "mixed",
            injective=["a"],
        )
    # Compiling a whole export passes the assumption exactly where a requirement was recorded, so a
    # nest whose subscripts the caller cannot check stays rejected.
    package = compile_resident_entries(export, tmp_path / "entries")
    compiled = {item["region"]["procedure"] for item in package["entries"]}
    assert {
        "walls::correct",
        "walls::relax",
        "walls::by_index",
        "walls::pair",
        "walls::computed",
        "walls::coloured",
    } <= compiled
    rejected = {item["procedure"] for item in package["rejected"]}
    assert {"walls::shifted", "walls::mixed", "walls::accumulated"} <= rejected


def test_the_call_block_binds_fields_and_checks_before_it_runs(
    exported, tmp_path
):
    (entry,) = entries(exported, "correct")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = entry_call_block(item["region"], item["entry"])
    assert (
        "use fort_scoped_memory, only: FORT_SCOPE_GPU, FORT_SCOPE_INTEGER32, FORT_SCOPE_REAL64"
        in block
    )
    assert (
        "resident%bind_field(c_loc(points(lbound(points,1))%flux), &\n"
        "          int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &\n"
        "          .false.,origin='walls::correct::points%flux')"
    ) in block
    # The fields' lower bounds are those of the list.
    assert (
        block.count("lbound(points,1), &") + block.count("lbound(points,1)))")
        == 3
    )
    order = [
        block.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((SIZE(points)) >= (1))\n",
            "      if (fort_resident) fort_resident = allocated(points)\n",
            "      if (fort_resident) fort_resident = size(points) > 0\n",
            "resident%bind_field(",
            "if (any(fort_checked /= [resident%generation, resident%changed([",
            "DO i = 1, SIZE(points)",
            "fort_resident = fort_distinct",
            "call resident_require(fort_device_run(",
            "if (resident%active .and. ((SIZE(points)) >= (1))) call resident%publish()",
            "@ORIGINAL@",
        )
    ]
    assert order == sorted(order)
    assert block.rstrip().endswith("@ORIGINAL@\n      endif\n    end block")


def test_the_answer_of_the_check_is_kept_while_what_it_read_stays(
    exported, tmp_path
):
    # A later call with another n, or with the array written reallocated, visits other tuples: it checks again.
    (entry,) = entries(exported, "by_index")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = entry_call_block(item["region"], item["entry"])
    key = "int(n, c_int64_t), int(lbound(a, 1), c_int64_t), int(ubound(a, 1), c_int64_t)]"
    assert block.count(key) == 2
    assert "integer(c_int64_t), save :: fort_checked(6) = -1_c_int64_t" in block


def test_all_tuples_of_an_array_are_checked_in_one_mask(exported, tmp_path):
    (entry,) = entries(exported, "pair")
    package = compile_resident_entries(
        {**exported[1], "entries": [entry], "rejected": []},
        tmp_path / "entries",
    )
    (item,) = package["entries"]
    block = entry_call_block(item["region"], item["entry"])
    # An element that the two nests both name must be found, so their tuples share the mask.
    assert block.count(" allocate(fort_seen_") == 1
    assert block.count("deallocate(fort_seen_1)") == 1
    first = block.index("else if (fort_seen_1(cell(i))) then")
    second = block.index("else if (fort_seen_1(cell(i) + 1)) then")
    assert (
        block.index("allocate(fort_seen_1(")
        < first
        < second
        < block.index("deallocate(fort_seen_1)")
    )


# A list of a type that extends another: its elements have the components of both.
EXTENDED = """module sources
implicit none
type :: grid_volume
  integer :: xi, yj
end type
type, extends(grid_volume) :: flux_volume
  real(8) :: flux
end type
type, extends(flux_volume) :: heat_volume
end type
type(heat_volume), allocatable :: heat(:)
contains
subroutine add_sources(t)
real(8), contiguous, intent(inout) :: t(:,:)
integer :: i
associate (x => t, src => heat)
do i = 1, size(src)
associate (xi => src(i)%xi, yj => src(i)%yj)
x(xi, yj) = x(xi, yj) + src(i)%flux
end associate
end do
end associate
end subroutine
end module
"""


def test_a_component_of_a_type_that_another_extends_is_a_field_of_the_extending_type_too(
    tmp_path,
):
    source = tmp_path / "sources.f90"
    source.write_text(EXTENDED)
    result = prepare(
        ResidentProject((source,), Selection(("sources::add_sources",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (1, [])
    text = (tmp_path / "prepared/sources/sources.f90").read_text()
    # The names the constructs gave the list and its components are written out, and each component is bound
    # where it stands in an element, whichever type of the line declares it.
    for member, kind in (
        ("flux", "REAL64"),
        ("xi", "INTEGER32"),
        ("yj", "INTEGER32"),
    ):
        assert (
            f"resident%bind_field(c_loc(heat(lbound(heat,1))%{member}), &\n"
            f"          int(storage_size(heat)/8,c_size_t),size(heat,kind=c_size_t),FORT_SCOPE_{kind}, &\n"
        ) in text
    assert (
        "t(heat(i)%xi, heat(i)%yj) = t(heat(i)%xi, heat(i)%yj) + heat(i)%flux\n"
        in text
    )


LEVELS = """module grids
implicit none
type level_t
  integer :: nx
  real(8) :: weight
end type
type(level_t), allocatable :: levels(:)
contains
subroutine smooth(level, a)
integer, intent(in) :: level
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, levels(level)%nx
  a(i) = a(i) * levels(level)%weight
end do
end subroutine
end module
"""


def test_a_nest_may_read_the_fields_of_one_element_that_its_loops_do_not_choose(
    tmp_path,
):
    # The element's subscript stays the same while the nest runs, as that of a plain array's element may; an
    # array of objects is none whose element is one value, and its fields are bound.
    source = tmp_path / "grids.f90"
    source.write_text(LEVELS)
    exported = export_resident_entries(
        [source], ["grids::smooth"], tmp_path / "exported"
    )
    assert exported["rejected"] == []
    (entry,) = exported["entries"]
    assert {resource["name"] for resource in entry["resources"]} >= {"a"}


HANDED = """module walls
implicit none
type point
  integer :: xi
  real(8) :: flux
end type
type(point), allocatable :: points(:)
integer :: n
contains
subroutine kept(u)
real(8), contiguous, intent(inout) :: u(:)
integer :: i
do i = 1, n
  u(points(i)%xi) = points(i)%flux
end do
end subroutine
subroutine handed(objects, u)
type(point), intent(inout) :: objects(:)
real(8), contiguous, intent(in) :: u(:)
integer :: i
do i = 1, n
  objects(i)%flux = u(objects(i)%xi)
end do
end subroutine
end module
"""


def test_an_array_of_derived_type_is_asked_whether_it_is_there_and_stands_in_one_piece(
    tmp_path,
):
    # The nests run for n elements, which says nothing of whether the array is allocated or which elements a
    # dummy of assumed shape was handed: a field is bound as every so many bytes from the first element.
    source = tmp_path / "walls.f90"
    source.write_text(HANDED)
    exported = export_resident_entries([source], None, tmp_path / "exported")
    package = compile_resident_entries(
        {**exported, "rejected": []}, tmp_path / "entries"
    )
    blocks = {
        item["region"]["procedure"]: entry_call_block(
            item["region"], item["entry"]
        )
        for item in package["entries"]
    }
    kept, handed = blocks["walls::kept"], blocks["walls::handed"]
    # Neither the size nor a field of an array that is not allocated may be asked for.
    order = [
        kept.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((n) >= (1))\n",
            "      if (fort_resident) fort_resident = allocated(points)\n",
            "      if (fort_resident) fort_resident = size(points) > 0\n",
            "resident%bind_field(",
        )
    ]
    assert order == sorted(order)
    assert "is_contiguous" not in kept
    order = [
        handed.index(text)
        for text in (
            "      fort_resident = resident%active .and. ((n) >= (1)) .and. size(objects) > 0\n",
            "      if (fort_resident) fort_resident = is_contiguous(objects)\n",
            "resident%bind_field(",
        )
    ]
    assert order == sorted(order)
