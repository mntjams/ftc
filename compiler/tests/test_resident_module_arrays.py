"""
Host routines that use module arrays without being handed them, called from
selected routines.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.scopes.resident_entries import (
    compile_resident_entry,
    export_resident_entries,
)
from compiler.tests.resident_application_support import (
    PreparedSource,
    find_fortran_compiler,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    directory = tmp_path_factory.mktemp("module-arrays")

    # The calls are judged where they stand, as those of host routines that
    # cannot be followed.
    record, prepared_texts = prepare_sources(
        directory,
        (RESIDENT / "module_arrays/state.f90",),
        (
            "work::step",
            "work::finish",
            "work::maybe",
            "work::unless_empty",
            "state::relax",
        ),
    )
    text = prepared_texts["state.f90"]

    # The routines of the second module, where the calls are.
    return PreparedSource(record, text[text.index("module work") :])


def test_call_gets_module_arrays_used_by_host_routine(prepared):
    record, text = prepared
    found = {
        item["text"]: (item["arrays"], item["access"])
        for item in record["audit"]
    }

    # show reads u, which the entry of step keeps on the device under the name
    # w; deeper only calls show.
    assert found["CALL show(total)"] == (["u"], "arrays")
    assert found["CALL deeper(total)"] == (["u"], "arrays")

    # The local array u of step hides the module's, so the block gets the
    # module's under a name of its own.
    show = text[text.index("call relax()") : text.index("call show(total)")]
    assert (
        show.index("use state, only: fort_state_u => u")
        < show.index("fort_host1 = allocated(fort_state_u)")
        < show.index(
            "call resident%observe([ &\n          resident%held(fort_state_u)])"
        )
    )
    assert "host_modify" not in show

    # The intrinsic cpu_time sees only its argument.
    # A selected routine sees to its own arrays.
    assert "CALL cpu_time(total)" not in found
    assert "CALL relax" not in found


def test_host_owns_module_array_during_call_to_routine_that_changes_it(
    prepared,
):
    record, text = prepared
    found = {
        item["text"]: (item["arrays"], item["access"])
        for item in record["audit"]
    }
    assert found["CALL tune"] == (["u"], "arrays")
    tune = text[
        text.index("call deeper(total)") : text.index("call peek(total)")
    ]
    assert tune.index(
        "call resident%host_takes([ &\n          resident%held(fort_state_u)])"
    ) < tune.index("call tune()")


def test_array_that_cannot_be_named_at_call_brings_every_value_back(
    prepared,
):
    record, text = prepared
    found = {
        item["text"]: (item["arrays"], item["access"])
        for item in record["audit"]
    }

    # hidden is private to its module: the call cannot ask for it alone.
    assert found["CALL peek(total)"] == (["hidden"], "publish")
    peek = text[text.index("call tune()") : text.index("call peek(total)")]
    assert "if (resident%active) call resident%publish()" in peek


def test_host_routine_deallocating_module_array_ends_device_stay(
    prepared,
):
    record, text = prepared
    found = {
        item["text"]: (item["arrays"], item["access"])
        for item in record["audit"]
    }
    assert found["CALL drop"] == (["u"], "leave")
    finish = text[
        text.index("subroutine finish") : text.index("subroutine maybe")
    ]
    assert finish.index(
        "if (resident%active) call resident%end_epoch()"
    ) < finish.index("call drop()")


@pytest.mark.parametrize(
    ("routine", "condition"),
    [("maybe", "wanted"), ("unless_empty", "w(1) > 0")],
)
def test_call_under_condition_ends_stay_only_where_condition_holds(
    prepared, routine, condition
):
    record, text = prepared
    found = {item["text"]: item["access"] for item in record["audit"]}
    assert found[f"IF ({condition}) CALL drop"] == "leave"
    body = read_routine_text(text, routine)
    test = body.index(f"if ({condition}) then")
    if routine == "unless_empty":
        assert (
            body.index("call resident%observe(")
            < body.index("resident%held(w)")
            < test
        )
    assert (
        test
        < body.index("if (resident%active) call resident%end_epoch()")
        < body.index("CALL drop")
        < body.index("end if")
    )


def test_entry_binds_renamed_module_array_under_name_its_nest_uses(
    prepared,
):
    _record, text = prepared
    step = text[text.index("subroutine step") : text.index("call relax()")]

    # In step the module's u is called w, and u is a local array that the nest
    # does not touch.
    assert (
        "resident%bind_real64(w,lbound(w),.true., &\n          origin='work::step::u',tolerant=.true.)"
        in step
    )
    assert "bind_real64(u," not in step
    assert "lbound(w,1)" in step


def test_host_code_that_reads_field_of_list_gets_that_field_and_one_that_changes_it_every_value(
    tmp_path,
):
    text = dedent("""\
            module walls
            type point
            integer :: xi
            real(8) :: flux
            end type
            type(point), allocatable :: points(:)
            integer :: n
            contains
            subroutine relax(u, total)
            real(8), contiguous, intent(inout) :: u(:)
            real(8), intent(out) :: total
            integer :: i
            do i = 1, size(points)
            points(i)%flux = u(points(i)%xi)
            enddo
            n = n + 1
            total = points(1)%flux
            call show(total)
            points(1)%flux = 0
            end subroutine
            subroutine show(total)
            real(8), intent(inout) :: total
            total = total + points(2)%flux
            end subroutine
            end module
            """)
    record, prepared_texts = prepare_sources(
        tmp_path, {"walls.f90": text}, ("walls::relax",)
    )

    # The statement of the routine itself, and the one of the routine it
    # calls, which is followed.
    assert [
        (item["routine"], item["text"], item["arrays"])
        for item in record["audit"]
    ] == [
        ("walls::relax", "total = points(1) % flux", ["points%flux"]),
        ("walls::relax", "points(1) % flux = 0", ["points%flux"]),
        ("walls::show", "total = total + points(2) % flux", ["points%flux"]),
    ]
    text = prepared_texts["walls.f90"]

    # The device has the newest values of the field.
    # A statement that reads them gets the field, which the domain knows by
    # where its first value stands; nothing else comes back.
    tail = text[text.index("n = n + 1") :]
    asked = "if (size(points,kind=c_size_t) > 0) call resident%observe_field(c_loc(points(lbound(points, 1))%flux), size(points,kind=c_size_t))"
    assert tail.count(asked) == 2
    assert (
        tail.index("fort_host1 = allocated(points)")
        < tail.index(asked)
        < tail.index("total = points(1)%flux")
        < tail.index("call show(total)")
        < tail.rindex(asked)
        < tail.index("total = total + points(2)%flux")
    )

    # A statement that changes them has the domain's copy of the field come back
    # into the elements and be forgotten, so that the next entry gathers the
    # field anew; nothing else moves.
    assert "publish" not in tail
    assert (
        tail.index("call show(total)")
        < tail.index("call resident%host_objects(.true., c_loc(points), &")
        < tail.index("points(1)%flux = 0")
    )


def test_short_module_array_that_nests_only_read_is_given_to_entry_as_its_values(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "module_arrays/flow.f90",),
        ("flow::step",),
        minimum_nests=2,
    )

    # The array has no place on the device, so the condition on it in host code
    # needs nothing.
    assert prepared["audit"] == []
    text = prepared_texts["flow.f90"]
    first = text[text.index("block") : text.index("end block")]
    assert "bind_real64(a," in first
    assert "(kinds," not in first
    assert (
        """\
          kinds(1), &
          kinds(2), &
"""
        in first
    )

    # Should an entry elsewhere keep it, its values come back before the call
    # reads them.
    assert "call resident%observe([resident%held(kinds)])" in first

    # In the entry it is an array of the entry's own that every iteration fills,
    # also for what the nest calls.
    region = next(
        text
        for text in map(
            Path.read_text, (tmp_path / "prepared/extracted").glob("*.f90")
        )
        if "kinds" in text
    )
    assert "integer :: kinds(1:2)\n" in region
    assert (
        dedent("""\
            kinds(1) = fort_region_value_1
            kinds(2) = fort_region_value_2
            """)
        in region
    )


LIMITS = dedent("""\
    module m
    integer :: lim(3), kinds(2)
    contains
    subroutine s(a)
    real(8), intent(inout) :: a(:,:,:)
    integer :: i, j, k
    do k = 1, size(a, 3)
      do j = 1, BOUND
        do i = 1, size(a, 1)
          if (wall(i)) a(i,j,k) = a(i,j,k) + 1
        end do
      end do
    end do
    end subroutine
    pure logical function wall(i)
    integer, intent(in) :: i
    wall = kinds(1) == 1 .and. i > lim(1)
    end function
    pure integer function upto(k)
    integer, intent(in) :: k
    upto = lim(2) + k
    end function
    end module
    """)


@pytest.mark.parametrize(
    ("bound", "loops"),
    [("size(a, 2)", "i,j,k"), ("lim(k)", None), ("upto(k)", "k")],
)
def test_values_of_module_array_are_set_where_all_loops_can_still_run_at_once(
    tmp_path, bound, loops
):
    source = tmp_path / "m.f90"
    source.write_text(LIMITS.replace("BOUND", bound))
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    values = "kinds(1) = fort_region_value_1\n"

    # A statement between two loops leaves the outer one alone to run in
    # parallel: the values are set in the innermost loop, unless a loop on the
    # way needs them for its bounds, in what it reads or in what it calls.
    before = text[: text.index(values)].rstrip().splitlines()[-1].strip()
    assert before.startswith("DO i = 1" if loops == "i,j,k" else "DO k = 1")
    if loops is None:
        # A loop whose bound is an element that changes from one iteration to
        # the next is not compiled.
        return
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert f"schedule fastest-first [{loops}]" in report["execution_plan"]


# A routine that the nest calls reads an array of its own module, which the
# calling module does not use.
CELLS = dedent("""\
    module cells
    implicit none
    private
    public :: solid{public}
    logical, allocatable :: mask(:)
    contains
    pure logical function solid(i)
    integer, intent(in) :: i
    solid = .not. mask(i)
    end function
    end module
    module fields
    use cells, only: solid
    implicit none
    contains
    subroutine clear(a)
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    do i = 1, size(a)
    if (solid(i)) a(i) = 0
    end do
    end subroutine
    end module
    """)


def test_block_uses_own_name_for_module_array_of_called_routine(
    tmp_path,
):
    def prepare_cells(name, public):
        directory = tmp_path / name
        return prepare_sources(
            directory,
            {"fields.f90": CELLS.format(public=public)},
            ("fields::clear",),
        ).select_source("fields.f90")

    # The module lets others use the array: the block that calls the entry does,
    # under a name no other has.
    result, text = prepare_cells("public", ", mask")
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (1, [])
    assert "      use cells, only: fort_cells_mask => mask\n" in text
    assert (
        "fort_handle_mask=resident%bind_logical32(fort_cells_mask,lbound(fort_cells_mask),.true., &\n"
        in text
    )

    # An allocatable array that the nest only reads may not be there when the
    # nest reads none of it: its bounds are asked where it is known to exist.
    assert "          fort_low_mask = lbound(fort_cells_mask)\n" in text
    assert "fort_low_mask(1)))" in text

    # The module keeps it to itself: nothing outside can hand it to an entry,
    # and the nest stays with the host.
    result, text = prepare_cells("private", "")
    summary = result["selection"]
    assert [item["reason"] for item in summary["rejected"]] == [
        "a variable of a routine the nest calls has no name here: cells::mask"
    ]
    assert "fort_device_run" not in text


def test_host_gets_module_component_changed_by_called_routine(
    tmp_path,
):
    # bump, of another module, changes state%total, which the entry of init
    # keeps; step does not see state.
    _, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "module_arrays/objects.f90",),
        ("first::init", "second::step"),
    )
    text = prepared_texts["objects.f90"]
    step = text[text.index("subroutine step") :]
    assert "use types, only: fort_types_state => state" in step
    assert step.index(
        "call resident%host_takes([ &\n          resident%held(fort_types_state%total)])"
    ) < step.index("call bump(k)")


# A function of the nest reads an element field of an array of another module,
# which the routine that holds the nest does not use.
def test_host_code_names_element_field_of_another_module_through_its_array(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "module_arrays/forces.f90",),
        ("forces::buoyancy", "forces::buoyancy::apply"),
    )
    assert prepared["selection"]["entries"] == 1

    # The loop runs on the host where the entry does not: before it, the
    # field of the gases comes back, named through the array.
    # It is asked for by where its first value stands, as a field of the
    # routine's own module is: a section of the array would be handed on as a
    # copy.
    text = prepared_texts["forces.f90"]
    host = text[text.index("      else\n") :]
    assert "use gases, only: fort_gases_species => species\n" in host
    assert "fort_host3 = allocated(fort_gases_species)\n" in host
    assert (
        "if (size(fort_gases_species,kind=c_size_t) > 0) call resident%observe_field(c_loc(fort_gases_species(lbound(fort_gases_species, 1))%eps), size(fort_gases_species,kind=c_size_t))"
        in host
    )
    assert "resident%held(fort_gases_species%eps)" not in host


def test_branch_decided_by_element_given_as_value_is_not_taken_out(
    tmp_path,
):
    # c(3) comes to the entry as a value, under a name the caller does not have:
    # the call cannot ask it whether to run the entry, so the branch that only
    # the host can run keeps the nest on the host.
    source = tmp_path / "m.f90"
    source.write_text(
        dedent("""\
            module m
            implicit none
            real :: c(4)
            contains
            subroutine fail(k)
            integer :: k
            stop 1
            end subroutine
            subroutine s(a, b, n, k)
            integer :: n, k, i
            real :: a(n), b(n)
            do i = 1, n
              if (c(3) <= 0) call fail(k)
              a(i) = a(i) + c(3) * b(i)
            end do
            end subroutine
            end module
            """)
    )
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    assert not any(
        "fort_fixed" in condition
        for item in exported["entries"]
        for condition in item.get("unless", ())
    )
