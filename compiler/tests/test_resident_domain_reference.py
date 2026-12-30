"""
The resident domain over the reference backend of the runtime, which keeps the
device copies in host memory: lifetimes that need no GPU.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_absent_support import HEAT, ROUTINES
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
    require_fortran,
)
from compiler.tests.scoped_runtime_support import (
    RUNTIME,
    Status,
)
from compiler.tests.source_paths import RESIDENT, SCOPED

pytestmark = pytest.mark.native


class ReferenceDomain(NamedTuple):
    """The Fortran compiler, built domain modules and reference object."""

    fortran: str
    directory: Path
    runtime_object: Path


@pytest.fixture(scope="module", name="reference_domain")
def build_reference_domain(
    tmp_path_factory, reference_runtime
) -> ReferenceDomain:
    """Compile the domain for use with the shared reference object."""
    fortran = require_fortran()
    directory = tmp_path_factory.mktemp("reference_domain")
    for source in (
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        SCOPED / "client.f90",
    ):
        command = [
            fortran,
            "-c",
            str(source),
            "-J",
            str(directory),
            "-o",
            str(directory / f"{source.stem}.o"),
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=300)
    return ReferenceDomain(fortran, directory, reference_runtime / "runtime.o")


def compile_program(
    reference_domain: ReferenceDomain, directory: Path, program: Path
) -> Path:
    """Compile a program with the domain; return the executable."""
    fortran, built, runtime_object = reference_domain
    executable = directory / "program"
    subprocess.run(
        [
            fortran,
            "-I",
            str(built),
            str(program),
            str(built / "scoped_memory.o"),
            str(built / "resident_domain.o"),
            str(built / "client.o"),
            str(runtime_object),
            "-lstdc++",
            "-lpthread",
            "-o",
            str(executable),
        ],
        cwd=directory,
        check=True,
        capture_output=True,
        timeout=300,
    )
    return executable


def run_executable(
    executable: Path, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run the program with these variables in its environment."""
    return subprocess.run(
        [str(executable)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **environment},
    )


def run(
    reference_domain, directory: Path, program: Path, **environment: str
) -> list[str]:
    """
    Compile a program with the domain, run it with these variables in its
    environment, and return what it prints.
    """
    executable = compile_program(reference_domain, directory, program)
    result = run_executable(executable, **environment)
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


# A REAL32 array of a shape that it takes from a pointer over one element.
# Only its address and its shape are used: nothing of it is read or written.
LARGE = dedent("""\
    program large
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), target :: one(1)
      real(c_float), pointer :: b(:,:,:)
      integer(c_int64_t) :: handle
      call c_f_pointer(c_loc(one), b, [{shape}])
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      handle = owner%bind_real32(b, lbound(b), .true.)
      print '(l1)', handle /= 0
      print '(i0)', size(owner%held(b))
      call owner%release(b)
      print '(l1)', owner%kept([handle])
      call owner%close()
    end program
    """)


# A default INTEGER counts 2**31 elements as -2**31, and 2**32 as none.
@pytest.mark.parametrize("shape", ["2048, 1024, 1024", "2048, 2048, 1024"])
def test_array_past_default_integer_count_is_kept_and_released(
    reference_domain, tmp_path, shape
):
    # Bound, asked for by host statements, and retired by its release.
    program = tmp_path / "program.f90"
    program.write_text(LARGE.format(shape=shape))
    assert run(reference_domain, tmp_path, program) == ["T", "1", "F"]


# Three sites of lent storage: one whose bounds shift on each call, one of
# which two calls are under way at once, as in a recursive routine, and one
# that comes back to one shape and then takes another once.
LENT = RESIDENT / "domain_reference/lent.f90"


def test_site_keeps_eight_idle_slots_of_lent_storage(
    reference_domain, tmp_path
):
    first, second = 64 * 64 * 64 * 4, 8 * 8 * 8 * 4
    third = 16 * 16 * 16 * 4 + 4 * 4 * 4 * 4
    during, after, next_epoch = map(int, run(reference_domain, tmp_path, LENT))

    # Of the 64 shapes of the first site, the 8 lent last; both of the second,
    # which two calls had at once; and both of the third.
    assert during == 8 * first + 2 * second + third

    # The end of an epoch takes nothing: the next one may ask for all of them.
    assert after == next_epoch == during

    # FORT_RESIDENT_WORK_SHAPES sets another count.
    two = run(reference_domain, tmp_path, LENT, FORT_RESIDENT_WORK_SHAPES="2")
    assert int(two[0]) == 2 * first + 2 * second + third


# The example of #50: one site borrows a 64 x 64 x 64 REAL32 slot 64 times,
# each returned before the next, the first bounds shifted by one each time.
# It prints the bytes lent storage keeps after the epoch, then for each slot
# what the runtime says of its handle and whether the domain keeps it.
SHIFTING = RESIDENT / "domain_reference/shifting.f90"


def test_shifting_bounds_keep_eight_slots_and_retire_registrations_of_others(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, SHIFTING)
    assert int(printed[0]) == 8 * 64 * 64 * 64 * 4
    answers = [
        (Status(int(status)), kept)
        for status, kept in zip(printed[1::2], printed[2::2], strict=True)
    ]

    # The runtime holds no registration of the 56 slots lent first, and the
    # domain does not keep them.
    assert answers[:56] == [(Status.STALE, "F")] * 56
    assert answers[56:] == [(Status.OK, "T")] * 8


# A site called with eight shapes in turn, four rounds: it prints how many
# calls after the first round got another slot than the first round's.
CYCLING = RESIDENT / "domain_reference/cycling.f90"


def test_site_with_no_more_shapes_than_limit_reuses_its_slots(
    reference_domain, tmp_path
):
    executable = compile_program(reference_domain, tmp_path, CYCLING)
    reused = run_executable(executable)
    assert reused.returncode == 0, reused.stderr
    assert reused.stdout.split() == ["0"]

    # With one shape more than it keeps, each call of the later rounds finds
    # its shape retired, and gets a new slot.
    churning = run_executable(executable, FORT_RESIDENT_WORK_SHAPES="7")
    assert churning.returncode == 0, churning.stderr
    assert churning.stdout.split() == [str(3 * 8)]


# A recursive routine five calls deep borrows at one site at each depth, the
# last two of the same shape, and the deepest call then borrows and returns
# four shapes more, one after another.
# Each call checks that its storage kept its values and its registration.
# The program prints whether all did, and the bytes lent storage keeps after
# the calls and after one more shape.
RECURSIVE = RESIDENT / "domain_reference/recursive.f90"

# The bytes of a slot of the recursive site per unit of its first extent.
PLANE = 8 * 8 * 4


def test_simultaneous_slots_beyond_limit_are_served_and_kept_while_borrowed(
    reference_domain, tmp_path
):
    intact, after, next_shape = run(
        reference_domain, tmp_path, RECURSIVE, FORT_RESIDENT_WORK_SHAPES="2"
    )
    assert intact == "T"

    # Each slot past the limit went as it came back: those of the two outermost
    # calls, which came back last, stay.
    assert int(after) == (1 + 2) * PLANE

    # The outermost call returned its slot last: it and the new one stay.
    assert int(next_shape) == (1 + 20) * PLANE


# The example of #50 with a device copy of each slot, written whole on the
# device.
# The program prints the bytes of device copies the context counts after the
# epoch, the bytes the reference backend holds then, and the bytes it holds
# after close.
DEVICE_COPIES = RESIDENT / "domain_reference/device_copies.f90"


def test_retirement_and_close_free_device_copies_of_lent_storage(
    reference_domain, tmp_path
):
    counted, held, closed = map(
        int, run(reference_domain, tmp_path, DEVICE_COPIES)
    )
    assert counted == held == 8 * 64 * 64 * 64 * 4
    assert closed == 0


@pytest.mark.parametrize(
    ("program", "shapes"), [(SHIFTING, "8"), (RECURSIVE, "2")]
)
def test_close_leaves_no_lent_storage_allocated(
    reference_domain, tmp_path, program, shapes
):
    valgrind = shutil.which("valgrind")
    if not valgrind:
        pytest.skip("valgrind unavailable")
    executable = compile_program(reference_domain, tmp_path, program)
    result = subprocess.run(
        [valgrind, "--leak-check=full", "--error-exitcode=99", str(executable)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "FORT_RESIDENT_WORK_SHAPES": shapes},
    )

    # No access to storage after it was freed, and nothing left at exit.
    assert result.returncode == 0, result.stderr
    assert "in use at exit: 0 bytes in 0 blocks" in result.stderr


def test_assumed_size_holds_only_storage_from_start_onward(
    reference_domain, tmp_path
):
    program = RESIDENT / "domain_reference/assumed_size.f90"
    run(reference_domain, tmp_path, program)


# An array without an element whose address is that of a kept one, and storage
# lent without an element.
EMPTY = RESIDENT / "domain_reference/empty.f90"


def test_array_without_element_holds_nothing(reference_domain, tmp_path):
    # A tolerant binding keeps none of it, host statements that ask for it get
    # no handle, and its release retires nothing.
    # Storage without an element takes no slot, and its return frees it.
    assert run(reference_domain, tmp_path, EMPTY) == ["T", "0", "T", "0"]


# Storage lent for 2**31 REAL32 elements, which a default INTEGER counts as
# -2**31: 8 GiB of address space that nothing touches.
# Without that much, the program says so and stops.
LARGE_SLOT = RESIDENT / "domain_reference/large_slot.f90"


def test_storage_lent_past_default_integer_count_is_returned(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, LARGE_SLOT)
    if printed == ["unreserved"]:
        pytest.skip("8 GiB of address space cannot be reserved here")

    # The slot takes the storage back, and the domain closes with none lent.
    assert printed == [str(2**33), "F"]


# Storage lent for 2**63 REAL32 elements, whose bytes wrap to none in 64 bits.
OVERFLOW = RESIDENT / "domain_reference/overflow.f90"


def test_storage_past_byte_count_is_refused(reference_domain, tmp_path):
    # The domain stops with a message instead of lending less.
    result = run_executable(
        compile_program(reference_domain, tmp_path, OVERFLOW)
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "workspace size overflows" in result.stderr


# A field of four elements of derived type that the device is taken to have
# written, which host statements then ask for through 2**31 elements: the four
# and others after them.
# The host's values change behind the domain's back first: the copy's come back
# over them only where the field is asked for.
FIELD = RESIDENT / "domain_reference/field.f90"


def test_field_asked_for_through_elements_past_default_integer_count_comes_back(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, FIELD)
    assert printed == ["1.0", "2.0", "3.0", "4.0"]


# The registration that a preparation of HEAT writes for ``t`` in ``step``,
# where ``t`` has 2**32 REAL64 elements over one: of none, it would bind the
# stand-in.
# The element is on the heap, above the stand-in, so that neither stands in
# the memory of the other.
REGISTRATION = dedent("""\
    program registration
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: resident
      real(c_double), save, target :: fort_none_t(1,1) = 0
      integer :: fort_low_t(2)
      integer(c_int64_t) :: fort_handle_t
      real(c_double), pointer :: one(:)
      real(c_double), pointer, contiguous :: t(:,:)
      allocate(one(1))
      call c_f_pointer(c_loc(one), t, [65536, 65536])
      call resident%begin_epoch(0_c_int, 1048576_c_size_t)
    {registration}
      print '(l1)', fort_handle_t /= 0
      print '(i0)', size(resident%held(t))
      print '(i0)', size(resident%held(fort_none_t))
      call resident%close()
    end program
    """)


def test_stand_in_registration_binds_array_past_default_integer_count(
    reference_domain, tmp_path
):
    _, prepared_texts = prepare_sources(tmp_path, (HEAT,), ROUTINES)
    text = prepared_texts["heat.f90"]
    step = read_routine_text(text, "step")
    lines = step.splitlines()

    # From the test of whether t has an element to the end of the stand-in's
    # branch.
    first = lines.index("          fort_low_t = lbound(t)") - 1
    last = next(
        number
        for number in range(first, len(lines))
        if lines[number].strip() == "endif"
    )
    registration = "\n".join(lines[first : last + 1])

    program = tmp_path / "program.f90"
    program.write_text(REGISTRATION.format(registration=registration))
    assert run(reference_domain, tmp_path, program) == ["T", "1", "0"]


# Two index arrays, of which the program writes the first in turn on the
# host and through the runtime's device access, between reads and
# observations that write neither.
WRITTEN = RESIDENT / "domain_reference/written.f90"


def test_writes_that_runtime_accepts_move_write_version_of_arrays(
    reference_domain, tmp_path
):
    # Reads and observations leave the write version.
    # A host access and a device access that write the first array move it,
    # and the second's stays.
    assert run(reference_domain, tmp_path, WRITTEN) == ["T", "F", "F", "F", "T"]


# A rank-two array of derived type bound with extents, cached on the second
# bind, and distinguished from a bind with different extents.
FIELD_EXTENTS = RESIDENT / "domain_reference/field_extents.f90"


def test_bind_field_with_extents_preserves_shape_and_observes_back(
    reference_domain, tmp_path
):
    assert run(reference_domain, tmp_path, FIELD_EXTENTS) == [
        "T",
        "T",
        "1.0",
        "2.0",
        "3.0",
        "4.0",
        "5.0",
        "6.0",
    ]


# host_objects(.true.) advances stamp even when no mirror exists or overlaps,
# while host_objects(.false.) leaves stamp unchanged.
HOST_OBJECTS_STAMP = RESIDENT / "domain_reference/host_objects_stamp.f90"


def test_host_objects_write_advances_stamp_without_overlapping_mirror(
    reference_domain, tmp_path
):
    assert run(reference_domain, tmp_path, HOST_OBJECTS_STAMP) == [
        "1",
        "1",
        "0",
        "1",
        "1",
    ]


def test_odd_length_fields_keep_last_value_and_adjacent_field(
    reference_domain, tmp_path
):
    program = RESIDENT / "domain_reference/odd_fields.f90"
    assert run(reference_domain, tmp_path, program) == [
        "3",
        "5",
        "7",
        "0.25",
        "0.50",
        "0.75",
        "1.00",
        "1.00",
        "1.00",
    ]


def test_vanishing_array_is_forgotten_where_another_may_stand(
    reference_domain, tmp_path
):
    program = RESIDENT / "domain_reference/vanishing.f90"
    assert run(reference_domain, tmp_path, program) == [
        "T",
        "T",
        "F",
        "T",
        "F",
    ]
