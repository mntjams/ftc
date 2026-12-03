"""Host code that cannot run on the device takes the arrays it touches from the domain, and nothing else.

Every value comes back, and every buffer is let go, only where what the code
reaches is not known. An entry whose statements run on the host after all
gives them the access they would have as host code; a write where control
leaves the statements, or in the opening statement of a construct, takes its
arrays before the statements; a field of the elements of an array of derived
type, and such an array as a whole, have what the domain keeps of their
fields come back and, where they change, be forgotten.
"""

from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

pytestmark = pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

OBJECTS = """module objects
  implicit none
  type point
    real(8) :: x, w
  end type
  type(point), allocatable :: pts(:), saved(:)
  integer, allocatable :: marks(:)
  integer :: n
contains
  logical function bump(a)
    real(8), intent(inout) :: a(:)
    a(1) = a(1) + 1
    bump = a(1) > 2
  end function
  subroutine step(a, v)
    real(8), contiguous, intent(inout) :: a(:)
    real(8), optional, allocatable, intent(inout) :: v(:)
    integer :: i
    do i = 1, size(pts)
      pts(i)%x = pts(i)%x + pts(i)%w
    end do
    do i = 1, size(marks)
      marks(i) = marks(i) + 1
    end do
    do i = 1, n
      a(i) = a(i) * 2
    end do
    if (bump(a)) then
      n = n + 1
    end if
    v(1) = 0
    pts(2)%x = 0
    pts = saved
    deallocate(marks)
    do i = 1, n
      a(i) = a(i) + 1
      if (a(i) > 9) stop 'too large'
    end do
  end subroutine
end module
"""


@pytest.fixture(scope="module")
def objects(tmp_path_factory):
    directory = tmp_path_factory.mktemp("objects")
    (directory / "objects.f90").write_text(OBJECTS)
    # The function is called where it stands, as host code: what it changes is the statement's.
    prepared = prepare(
        ResidentProject(
            (directory / "objects.f90",),
            Selection(("objects::step",)),
            follow=False,
        ),
        directory / "prepared",
        fortran=required_fortran(),
    )
    return prepared, (directory / "prepared/sources/objects.f90").read_text()


def before(text, statement):
    """The block of access that stands before a statement: from the last question of the domain before it."""
    end = text.index(statement)
    return text[text.rindex("fort_host = resident%active", 0, end) : end]


def test_nothing_publishes_where_what_the_code_reaches_is_known(objects):
    prepared, text = objects
    assert [(item["text"], item["access"]) for item in prepared["audit"]][
        :4
    ] == [
        ("IF (bump(a)) THEN", "arrays"),
        ("v(1) = 0", "arrays"),
        ("pts(2) % x = 0", "arrays"),
        ("pts = saved", "arrays"),
    ]
    assert "publish" not in text
    assert "host_modify" not in text
    assert "host_done" not in text


def test_an_entry_whose_statements_run_on_the_host_gives_them_its_arrays(
    objects,
):
    _prepared, text = objects
    # Where the device does not run the nests, they take what they would take as host code.
    nests = text.index("    do i = 1, size(marks)")
    fallback = text[
        text.rindex("call resident_require(fort_device_run(", 0, nests) : nests
    ]
    assert (
        "if (fort_host1) call resident%host_takes([ &\n              resident%held(marks)])"
        in fallback
    )
    assert (
        "if (fort_host) call resident%host_takes([ &\n              resident%held(a)])"
        in fallback
    )
    fields = text[: text.index("      pts(i)%x = pts(i)%x + pts(i)%w")]
    fields = fields[fields.rindex("call resident_require(fort_device_run(") :]
    # The field the nest changes comes back into the elements and is forgotten.
    assert "call resident%host_objects(.true., c_loc(pts), &" in fields


def test_the_opening_statement_of_a_construct_that_changes_an_array_takes_it_before_the_construct(
    objects,
):
    _prepared, text = objects
    access = before(text, "    if (bump(a)) then")
    assert (
        "call resident%host_takes([ &\n          resident%held(a)])\n    end block\n"
        in access
    )


def test_a_dummy_that_may_be_absent_and_unallocated_is_asked_whether_it_is_present_first(
    objects,
):
    _prepared, text = objects
    access = before(text, "    v(1) = 0")
    assert (
        access.index("fort_host1 = present(v)")
        < access.index("if (fort_host1) fort_host1 = allocated(v)")
        < access.index(
            "call resident%host_takes([ &\n          resident%held(v)])"
        )
    )


def test_a_field_or_an_array_of_derived_type_that_changes_has_its_copies_forgotten(
    objects,
):
    _prepared, text = objects
    for statement in ("    pts(2)%x = 0", "      pts = saved"):
        access = before(text, statement)
        assert "call resident%host_objects(.true., c_loc(pts), &\n" in access
        assert (
            "int(size(pts,kind=c_size_t)*(storage_size(pts)/8),c_size_t))"
            in access
        )
        # Where the elements do not stand one after the other, every copy goes.
        assert "call resident%host_objects(.true.)\n" in access


def test_a_released_array_of_any_type_is_let_go_by_itself(objects):
    _prepared, text = objects
    assert "if (fort_host1) call resident%release(marks)" in before(
        text, "    deallocate(marks)"
    )


def test_a_write_in_a_loop_that_control_leaves_takes_its_array_before_the_loop(
    objects,
):
    _prepared, text = objects
    access = before(
        text,
        "    do i = 1, n\n      a(i) = a(i) + 1\n      if (a(i) > 9) stop 'too large'",
    )
    assert (
        "call resident%host_takes([ &\n          resident%held(a)])" in access
    )


RENAMED = """module points
  implicit none
  type point
    integer :: at
  end type
  type(point), allocatable :: all_points(:)
end module
module mover
  implicit none
contains
  subroutine move(a, w)
    use points, only: p => all_points
    real(8), contiguous, intent(inout) :: a(:)
    real(8), contiguous, intent(in) :: w(:)
    integer :: i
    do i = 1, size(p)
      a(p(i)%at) = w(i)
    end do
  end subroutine
end module
"""


def test_a_field_is_named_as_the_procedure_names_its_array(tmp_path):
    for name, text in (
        ("points", RENAMED[: RENAMED.index("module mover")]),
        ("mover", RENAMED[RENAMED.index("module mover") :]),
    ):
        (tmp_path / f"{name}.f90").write_text(text)
    prepare(
        ResidentProject(
            (tmp_path / "points.f90", tmp_path / "mover.f90"),
            Selection(("mover::move",)),
            follow=False,
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = (tmp_path / "prepared/sources/mover.f90").read_text()
    # The entry writes through index values: where they repeat, its statements run on the host, and read the
    # field under the name the USE gives the array in this procedure.
    fallback = text[
        text.index("call resident_require(fort_device_run(") : text.index(
            "    do i = 1, size(p)"
        )
    ]
    assert (
        "call resident%observe_field(c_loc(p(lbound(p, 1))%at), size(p))"
        in fallback
    )
    assert "all_points" not in fallback


def test_the_prepared_source_compiles(objects, tmp_path):
    import subprocess

    prepared, text = objects
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    fortran = required_fortran()
    units = [
        runtime / "scoped_memory.f90",
        runtime / "resident_domain.f90",
        runtime / "resident_application.f90",
        *(
            Path(entry) / "shared_interface.f90"
            for entry in prepared["entries"]
        ),
    ]
    (tmp_path / "objects.f90").write_text(text)
    for index, unit in enumerate([*units, tmp_path / "objects.f90"]):
        result = subprocess.run(
            [
                fortran,
                "-c",
                "-fopenmp",
                "-ffree-line-length-none",
                "-Wall",
                "-Werror=implicit-interface",
                str(unit),
                "-o",
                f"unit{index}.o",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, unit.name + "\n" + result.stderr
