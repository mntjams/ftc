"""
The domain forgets a routine's own array before its storage ends.

Otherwise queued work would read freed storage, or write old values into the
array that stands there next.
"""

from typing import NamedTuple

import pytest

from compiler.resident.yields import collect_statements
from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "local_arrays"


class Ending(NamedTuple):
    """A routine of `arrays.f90` and where its array `v` ends."""

    routine: str

    # The statement that a release of `v` precedes, None without one.
    released_before: str | None

    # The kernels that a call launches.
    launches: int = 1


ENDINGS = [
    Ending("end_allocatable", "end subroutine", launches=2),
    Ending("end_assigned", "end subroutine"),
    Ending("end_automatic", "end subroutine"),
    Ending("end_fixed", "contains"),
    Ending("end_short", "end subroutine", launches=2),
    Ending("end_block", "end block"),
    Ending("end_exit", "exit"),
    Ending("end_unless_stopped", "end block", launches=2),
    Ending("end_object", "end subroutine"),
    Ending("return_early", "return"),
    Ending("return_in_branch", "return"),
    #
    # The condition reads the array first.
    Ending("return_after_read", "end subroutine"),
    #
    Ending("free_array", "deallocate"),
    Ending("free_in_one_line", "deallocate", launches=2),
    #
    # Storage that outlasts the call, or that the domain lends.
    Ending("keep_saved", None, launches=2),
    Ending("free_paired", None, launches=2),
]


# Routines whose own array `v` holds objects.
# The domain forgets its copies of their components.
OBJECTS = [
    Ending("end_objects", "end subroutine", launches=2),
    Ending("end_objects_after_call", "end subroutine"),
    Ending("end_objects_in_block", "end block"),
    Ending("end_objects_of_host", "contains"),
    Ending("end_component_of_element", "end subroutine", launches=2),
]


class Hiding(NamedTuple):
    """A routine whose array `v` ends where `v` means something else."""

    routine: str

    # The statement that ends it.
    text: str

    # The kernels that a call launches.
    launches: int


HIDINGS = [
    Hiding("hide_by_associate", "IF (early) RETURN", launches=2),
    Hiding("hide_from_exit", "IF (early) EXIT part", launches=2),
    Hiding("hide_by_use", "IF (early) RETURN", launches=2),
    Hiding("hide_by_declaration", "IF (v > 3) RETURN", launches=1),
    Hiding("hide_by_guard", "IF (v > 3) RETURN", launches=1),
]


# All but `hand_on`.
ROUTINES = (
    *("arrays::divide", "arrays::double", "arrays::copy", "arrays::end_*"),
    *("arrays::return_*", "arrays::keep_*", "arrays::free_*"),
    *("arrays::hide_*", "arrays::double_points"),
)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    return prepare_sources(
        tmp_path_factory.mktemp("arrays"),
        [SOURCES / "arrays.f90", SOURCES / "main.f90"],
        ROUTINES,
    )


@pytest.fixture(scope="module")
def resident_text(prepared):
    return prepared.select_source("arrays.f90")[1]


@pytest.mark.parametrize("row", ENDINGS, ids=lambda row: row.routine)
def test_domain_forgets_array_before_its_storage_ends(resident_text, row):
    routine = read_routine_text(resident_text, row.routine)
    name = "b%v" if row.routine == "end_object" else "v"
    _, release, after = routine.partition(f"call resident%release({name})\n")
    if row.released_before is None:
        assert not release
        return

    # END BLOCK closes the access, unless the access holds the statement.
    following = after.lower().splitlines()[:2]
    assert any(
        line.strip().startswith(row.released_before) for line in following
    )


def test_domain_can_take_address_of_objects(tmp_path, prepared):
    check_prepared_fortran(tmp_path, prepared.project)


def test_release_takes_no_arrays_from_device(prepared):
    releases = [
        finding
        for finding in prepared.project["audit"]
        if finding["access"] == "release"
    ]
    assert {finding["text"] for finding in releases} == {
        *("CONTAINS", "DEALLOCATE(other)", "DEALLOCATE(v)", "END BLOCK"),
        *("END BLOCK part", "END SUBROUTINE", "EXIT", "IF (early) RETURN"),
        *("IF (early) DEALLOCATE(v)", "RETURN"),
    }
    assert collect_statements(releases) == {}


def test_epoch_ends_before_host_routine_hands_on_its_own_array(prepared):
    assert {
        (finding["access"], finding["text"])
        for finding in prepared.project["audit"]
        if finding["access"] == "leave"
        and finding["routine"] == "$program::main"
    } == {("leave", "CALL hand_on(p, w)")}


@pytest.mark.parametrize("row", HIDINGS, ids=lambda row: row.routine)
def test_epoch_ends_where_name_of_array_means_something_else(prepared, row):
    (finding,) = (
        finding
        for finding in prepared.project["audit"]
        if finding["routine"] == f"arrays::{row.routine}"
        and finding["text"] == row.text
    )
    assert finding["access"] == "leave"
