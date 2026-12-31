"""
Host code that cannot run on the device takes the arrays it touches from the
domain, and nothing else.

Every value comes back, and every buffer is let go, only where what the code
reaches is not known. An entry whose statements run on the host after all
gives them the access they would have as host code; a write where control
leaves the statements, or in the opening statement of a construct, takes its
arrays before the statements; a field of the elements of an array of derived
type, and such an array as a whole, have what the domain keeps of their
fields come back and, where they change, be forgotten.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

OBJECTS = RESIDENT / "precise_fallbacks/objects.f90"


@pytest.fixture(scope="module")
def objects(tmp_path_factory):
    directory = tmp_path_factory.mktemp("objects")

    # The function is called where it stands, as host code: what it changes is
    # the statement's.
    return prepare_sources(
        directory,
        (OBJECTS,),
        ("objects::step",),
    ).select_source("objects.f90")


def find_access_before(text, statement):
    """
    Find the block of access that stands before `statement`.

    It begins at the last question of the domain before the statement.
    """
    end = text.index(statement)
    return text[text.rindex("fort_host = resident%active", 0, end) : end]


def test_nothing_publishes_where_what_code_reaches_is_known(objects):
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


def test_entry_whose_statements_run_on_host_gives_them_its_arrays(
    objects,
):
    _prepared, text = objects

    # Where the device does not run the nests, they take what they would take as
    # host code.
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


def test_opening_statement_of_construct_that_changes_array_takes_it_before_construct(
    objects,
):
    _prepared, text = objects
    access = find_access_before(text, "    if (bump(a)) then")
    assert (
        dedent("""\
            call resident%host_takes([ &
                      resident%held(a)])
                end block
            """)
        in access
    )


def test_dummy_that_may_be_absent_and_unallocated_is_asked_whether_it_is_present_first(
    objects,
):
    _prepared, text = objects
    access = find_access_before(text, "    v(1) = 0")
    assert (
        access.index("fort_host1 = present(v)")
        < access.index("if (fort_host1) fort_host1 = allocated(v)")
        < access.index(
            "call resident%host_takes([ &\n          resident%held(v)])"
        )
    )


def test_field_or_array_of_derived_type_that_changes_has_its_copies_forgotten(
    objects,
):
    _prepared, text = objects
    for statement in ("    pts(2)%x = 0", "      pts = saved"):
        access = find_access_before(text, statement)
        assert (
            "if (size(pts,kind=c_size_t) > 0) call resident%host_objects(.true., c_loc(pts), &\n"
            in access
        )
        assert (
            "int(size(pts,kind=c_size_t)*(storage_size(pts)/8),c_size_t))"
            in access
        )

        # Where the elements do not stand one after the other, every copy goes.
        assert "call resident%host_objects(.true.)\n" in access


def test_released_array_of_any_type_is_let_go_by_itself(objects):
    _prepared, text = objects
    assert "if (fort_host1) call resident%release(marks)" in find_access_before(
        text, "    deallocate(marks)"
    )


def test_write_in_loop_that_control_leaves_takes_its_array_before_loop(
    objects,
):
    _prepared, text = objects
    access = find_access_before(
        text,
        """\
    do i = 1, n
      a(i) = a(i) + 1
      if (a(i) > 9) stop 'too large'""",
    )
    assert (
        "call resident%host_takes([ &\n          resident%held(a)])" in access
    )


RENAMED = dedent("""\
    module points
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
    """)


def test_field_keeps_array_name_used_by_routine(tmp_path):
    split = RENAMED.index("module mover")
    _, prepared_texts = prepare_sources(
        tmp_path,
        {"points.f90": RENAMED[:split], "mover.f90": RENAMED[split:]},
        ("mover::move",),
    )
    text = prepared_texts["mover.f90"]

    # The entry writes through index values: where they repeat, its statements
    # run on the host, and read the field under the name the USE gives the array
    # in this routine.
    fallback = text[
        text.index("call resident_require(fort_device_run(") : text.index(
            "    do i = 1, size(p)"
        )
    ]
    assert (
        "call resident%observe_field(c_loc(p(lbound(p, 1))%at), size(p,kind=c_size_t))"
        in fallback
    )
    assert "all_points" not in fallback


@pytest.mark.parametrize(
    ("words", "access"),
    [
        ("character(3) :: words(:)", None),
        ("character(width) :: words(:)", None),
        ("character :: words(:)*3", None),
        ("character(3), allocatable :: words(:)", None),
        ("character(3), pointer :: words(:)", None),
        #
        # GNU Fortran compiles the question for these lengths only.
        ("character(*) :: words(:)", "arrays"),
        ("character(:), allocatable :: words(:)", "arrays"),
        #
        # The bytes of any array may be handed on as single characters.
        ("character(kind=c_char) :: words(:)", "publish"),
        ("character(3) :: words(:)*1", "publish"),
        ("character(size(a)) :: words(:)", "publish"),
        #
        # Such a dummy argument also takes them three by three.
        ("character(3) :: words(2)", "publish"),
    ],
)
def test_characters_get_access_only_if_they_may_be_bytes_of_array(
    tmp_path, words, access
):
    source = dedent(f"""\
        module work
          use iso_c_binding, only: c_char
          implicit none
          integer, parameter :: width = 3
        contains
          subroutine step(a, words, counts)
            real(8), intent(inout) :: a(:)
            {words}
            integer, intent(inout) :: counts(:)
            integer :: i
            do i = 1, size(a)
              a(i) = 2 * a(i)
            end do
            words(1) = 'n'
            counts(1) = 3
          end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )

    assert {item["text"]: item["access"] for item in prepared["audit"]} == {
        "counts(1) = 3": "arrays",
        **({"words(1) = 'n'": access} if access else {}),
    }
    assert ("%held(words)" in texts["work.f90"]) == (access == "arrays")
    check_prepared_fortran(tmp_path, prepared)


def test_prepared_source_compiles(objects, tmp_path):
    import subprocess

    prepared, text = objects
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    fortran = require_fortran()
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
