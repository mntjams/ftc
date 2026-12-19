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

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_absent_support import HEAT, PROCEDURES
from compiler.tests.resident_application_support import require_fortran
from compiler.tests.test_scoped_runtime import Status

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

pytestmark = pytest.mark.native


@pytest.fixture(scope="module")
def reference_domain(tmp_path_factory):
    """Compile the domain and the reference backend once; return both."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    fortran = require_fortran()
    directory = tmp_path_factory.mktemp("reference_domain")
    for command in (
        [
            compiler,
            "-std=c++17",
            "-DFORT_SCOPE_CPU_TEST",
            "-x",
            "c++",
            "-c",
            str(RUNTIME / "scoped_runtime.cu"),
            "-o",
            str(directory / "runtime.o"),
        ],
        *(
            [
                fortran,
                "-c",
                str(RUNTIME / source),
                "-J",
                str(directory),
                "-o",
                str(directory / f"{Path(source).stem}.o"),
            ]
            for source in ("scoped_memory.f90", "resident_domain.f90")
        ),
    ):
        subprocess.run(command, check=True, capture_output=True, timeout=300)
    return fortran, directory


def compile_program(reference_domain, directory: Path, program: str) -> Path:
    """Compile a program with the domain; return the executable."""
    fortran, built = reference_domain
    source = directory / "program.f90"
    source.write_text(program)
    executable = directory / "program"
    subprocess.run(
        [
            fortran,
            "-I",
            str(built),
            str(source),
            *(
                str(built / name)
                for name in (
                    "scoped_memory.o",
                    "resident_domain.o",
                    "runtime.o",
                )
            ),
            "-lstdc++",
            "-lpthread",
            "-o",
            str(executable),
        ],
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
    reference_domain, directory: Path, program: str, **environment: str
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
    program = LARGE.format(shape=shape)
    assert run(reference_domain, tmp_path, program) == ["T", "1", "F"]


# Three sites of lent storage: one whose bounds shift on each call, one of
# which two calls are under way at once, as in a recursive routine, and one
# that comes back to one shape and then takes another once.
LENT = dedent("""\
    program lent
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), pointer, contiguous :: values(:,:,:), inner(:,:,:)
      integer :: k
      call owner%begin_epoch(0_c_int, 268435456_c_size_t)
      do k = 1, 64
        call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
        values = 1
        call owner%work_done(values)
      enddo
      call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], values)
      call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], inner)
      call owner%work_done(inner)
      call owner%work_done(values)
      do k = 1, 3
        call owner%work(79_c_int64_t, [1, 1, 1], [16, 16, 16], values)
        call owner%work_done(values)
      enddo
      call owner%work(79_c_int64_t, [1, 1, 1], [4, 4, 4], values)
      call owner%work_done(values)
      print '(i0)', owner%lent_bytes()
      call owner%end_epoch()
      print '(i0)', owner%lent_bytes()
      call owner%begin_epoch(0_c_int)
      call owner%end_epoch()
      print '(i0)', owner%lent_bytes()
      call owner%close()
    end program
    """)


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
SHIFTING = dedent("""\
    program shifting
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      interface
        function fort_scope_layout_get(context, buffer, layout) bind(C) result(status)
          import c_int, c_int64_t, fort_scope_layout
          integer(c_int64_t), value :: context, buffer
          type(fort_scope_layout), intent(out) :: layout
          integer(c_int) :: status
        end function
      end interface
      type(resident_domain) :: owner
      type(fort_scope_layout) :: layout
      real(c_float), pointer, contiguous :: values(:,:,:)
      integer(c_int64_t) :: handles(64)
      integer :: k
      call owner%begin_epoch(0_c_int, 268435456_c_size_t)
      do k = 1, 64
        call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
        values = 1
        handles(k) = owner%bind_real32(values, lbound(values), .true., persistent=.true.)
        call owner%work_done(values)
      enddo
      call owner%end_epoch()
      print '(i0)', owner%lent_bytes()
      do k = 1, 64
        print '(i0,1x,l1)', fort_scope_layout_get(owner%context, handles(k), layout), owner%kept([handles(k)])
      enddo
      call owner%close()
    end program
    """)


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
CYCLING = dedent("""\
    program cycling
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), pointer, contiguous :: values(:,:,:)
      integer(c_int64_t) :: first(8), handle
      integer :: round, k, others
      others = 0
      call owner%begin_epoch(0_c_int, 268435456_c_size_t)
      do round = 1, 4
        do k = 1, 8
          call owner%work(80_c_int64_t, [1, 1, 1], [k, 4, 4], values)
          handle = owner%bind_real32(values, lbound(values), .false., persistent=.true.)
          if (round == 1) first(k) = handle
          if (handle /= first(k)) others = others + 1
          call owner%work_done(values)
        enddo
      enddo
      print '(i0)', others
      call owner%close()
    end program
    """)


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
RECURSIVE = dedent("""\
    module recursion
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      logical :: intact = .true.
    contains
      recursive subroutine descend(depth)
        integer, intent(in) :: depth
        real(c_float), pointer, contiguous :: values(:,:,:), other(:,:,:)
        integer(c_int64_t) :: handle
        integer :: k
        call owner%work(81_c_int64_t, [1, 1, 1], [min(depth, 4), 8, 8], values)
        values = depth
        handle = owner%bind_real32(values, lbound(values), .true., persistent=.true.)
        if (depth < 5) then
          call descend(depth + 1)
        else
          do k = 1, 4
            call owner%work(81_c_int64_t, [1, 1, 1], [10 + k, 8, 8], other)
            other = -1
            call owner%work_done(other)
          enddo
        endif
        if (.not. owner%kept([handle]) .or. any(values /= depth)) intact = .false.
        call owner%work_done(values)
      end subroutine
    end module

    program recursive
      use recursion
      implicit none
      real(c_float), pointer, contiguous :: values(:,:,:)
      call owner%begin_epoch(0_c_int, 268435456_c_size_t)
      call descend(1)
      print '(l1)', intact
      print '(i0)', owner%lent_bytes()
      call owner%work(81_c_int64_t, [1, 1, 1], [20, 8, 8], values)
      call owner%work_done(values)
      print '(i0)', owner%lent_bytes()
      call owner%close()
    end program
    """)

# The bytes of a slot of the recursive site per unit of its first extent.
PLANE = 8 * 8 * 4


def test_simultaneous_slots_beyond_limit_are_served_and_kept_while_borrowed(
    reference_domain, tmp_path
):
    intact, after, _ = run(
        reference_domain, tmp_path, RECURSIVE, FORT_RESIDENT_WORK_SHAPES="2"
    )
    assert intact == "T"

    # Each slot past the limit went as it came back: those of the two outermost
    # calls, which came back last, stay.
    assert int(after) == (1 + 2) * PLANE


def test_new_shape_after_recursion_retires_slot_idle_longest(
    reference_domain, tmp_path
):
    *_, next_shape = run(
        reference_domain, tmp_path, RECURSIVE, FORT_RESIDENT_WORK_SHAPES="2"
    )

    # The outermost call returned its slot last: it and the new one stay.
    assert int(next_shape) == (1 + 20) * PLANE


# The example of #50 with a device copy of each slot, written whole on the
# device.
# The program prints the bytes of device copies the context counts after the
# epoch, the bytes the reference backend holds then, and the bytes it holds
# after close.
DEVICE_COPIES = dedent("""\
    program device_copies
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      interface
        function fort_scope_test_reference_bytes() bind(C) result(bytes)
          import c_size_t
          integer(c_size_t) :: bytes
        end function
      end interface
      type(resident_domain) :: owner
      type(fort_scope_access) :: whole
      type(fort_scope_stats) :: stats
      type(c_ptr) :: device
      real(c_float), pointer, contiguous :: values(:,:,:)
      integer(c_int64_t) :: handle
      integer :: k
      whole%flags = ior(FORT_SCOPE_WRITE_ALL, FORT_SCOPE_OVERWRITE_ALL)
      call owner%begin_epoch(0_c_int, 268435456_c_size_t)
      do k = 1, 64
        call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
        handle = owner%bind_real32(values, lbound(values), .false., persistent=.true.)
        call resident_require(fort_scope_device_begin(owner%context, handle, whole, device))
        call resident_require(fort_scope_device_end(owner%context, handle))
        call owner%work_done(values)
      enddo
      call owner%end_epoch()
      call resident_require(fort_scope_stats_get(owner%context, stats))
      print '(i0)', stats%allocated_bytes
      print '(i0)', fort_scope_test_reference_bytes()
      call owner%close()
      print '(i0)', fort_scope_test_reference_bytes()
    end program
    """)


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


# An array without an element whose address is that of a kept one, and storage
# lent without an element.
EMPTY = dedent("""\
    program empty
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), target :: a(8)
      real(c_float), pointer :: e(:,:,:)
      real(c_float), pointer, contiguous :: values(:,:,:)
      integer(c_int64_t) :: handle
      a = 0
      call c_f_pointer(c_loc(a), e, [2048, 0, 1024])
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      handle = owner%bind_real32(a, lbound(a), .true.)
      print '(l1)', owner%bind_real32(e, lbound(e), .true., tolerant=.true.) == 0
      print '(i0)', size(owner%held(e))
      call owner%release(e)
      print '(l1)', owner%kept([handle])
      call owner%work(77_c_int64_t, [1, 1, 1], [2048, 0, 1024], values)
      print '(i0)', owner%lent_bytes()
      call owner%work_done(values)
      call owner%close()
    end program
    """)


def test_array_without_element_holds_nothing(reference_domain, tmp_path):
    # A tolerant binding keeps none of it, host statements that ask for it get
    # no handle, and its release retires nothing.
    # Storage without an element takes no slot, and its return frees it.
    assert run(reference_domain, tmp_path, EMPTY) == ["T", "0", "T", "0"]


# Storage lent for 2**31 REAL32 elements, which a default INTEGER counts as
# -2**31: 8 GiB of address space that nothing touches.
# Without that much, the program says so and stops.
LARGE_SLOT = dedent("""\
    program large_slot
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), pointer, contiguous :: values(:,:,:)
      integer(c_int64_t), pointer :: reserved(:)
      integer :: status
      allocate(reserved(1073741824_c_int64_t), stat=status)
      if (status /= 0) then
        print '(a)', 'unreserved'
        stop
      endif
      deallocate(reserved)
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      call owner%work(77_c_int64_t, [1, 1, 1], [2048, 1024, 1024], values)
      print '(i0)', owner%lent_bytes()
      call owner%work_done(values)
      print '(l1)', associated(values)
      call owner%close()
    end program
    """)


def test_storage_lent_past_default_integer_count_is_returned(
    reference_domain, tmp_path
):
    printed = run(reference_domain, tmp_path, LARGE_SLOT)
    if printed == ["unreserved"]:
        pytest.skip("8 GiB of address space cannot be reserved here")

    # The slot takes the storage back, and the domain closes with none lent.
    assert printed == [str(2**33), "F"]


# Storage lent for 2**63 REAL32 elements, whose bytes wrap to none in 64 bits.
OVERFLOW = dedent("""\
    program overflow
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      real(c_float), pointer, contiguous :: values(:,:,:)
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      call owner%work(77_c_int64_t, [1, 1, 1], [2097152, 2097152, 2097152], values)
      print '(i0)', owner%lent_bytes()
      call owner%work_done(values)
      call owner%close()
    end program
    """)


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
FIELD = dedent("""\
    program field
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type :: point
        real(c_double) :: x
        integer(c_int) :: tag
      end type
      type(resident_domain) :: owner
      type(point), target :: few(4)
      type(point), pointer :: many(:)
      integer(c_int64_t) :: handle
      few%x = [1, 2, 3, 4]
      call c_f_pointer(c_loc(few), many, [2147483648_c_int64_t])
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      handle = owner%bind_field(c_loc(few(1)%x), int(storage_size(few)/8, c_size_t), &
        4_c_size_t, FORT_SCOPE_REAL64, .true.)
      few%x = 0
      call owner%observe_field(c_loc(many(1)%x), size(many, kind=c_size_t))
      print '(4f4.1)', few%x
      call owner%close()
    end program
    """)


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
    module = tmp_path / "heat.f90"
    module.write_text(HEAT)
    prepare(
        ResidentProject((module,), Selection(PROCEDURES)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    text = (tmp_path / "prepared/sources/heat.f90").read_text()
    step = text[text.index("subroutine step") :].split("end subroutine", 1)[0]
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

    program = REGISTRATION.format(registration=registration)
    assert run(reference_domain, tmp_path, program) == ["T", "1", "0"]


# Two index arrays, of which the program writes the first in turn on the
# host and through the runtime's device access, between reads and
# observations that write neither.
WRITTEN = dedent("""\
    program written
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type(resident_domain) :: owner
      integer(c_int), target :: idx(4), jdx(4)
      integer(c_int64_t) :: first, second, before
      type(fort_scope_access) :: access
      type(c_ptr) :: device
      idx = [1, 2, 3, 4]
      jdx = [4, 3, 2, 1]
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      first = owner%bind(idx, lbound(idx), .true.)
      second = owner%bind(jdx, lbound(jdx), .true.)
      before = owner%written([first, second])
      call owner%observe([first, second])
      access%flags = FORT_SCOPE_READ_ALL
      call resident_require(fort_scope_device_begin(owner%context, first, access, device))
      call resident_require(fort_scope_device_end(owner%context, first))
      print '(l1)', owner%written([first, second]) == before
      call owner%host_takes([first])
      print '(l1)', owner%written([first, second]) == before
      print '(l1)', owner%written([second]) == owner%written([first, second])
      before = owner%written([first, second])
      access%flags = FORT_SCOPE_WRITE_ALL
      call resident_require(fort_scope_device_begin(owner%context, first, access, device))
      call resident_require(fort_scope_device_end(owner%context, first))
      print '(l1)', owner%written([first, second]) == before
      print '(l1)', owner%written([second]) < before
      call owner%close()
    end program
    """)


def test_writes_that_runtime_accepts_move_write_version_of_arrays(
    reference_domain, tmp_path
):
    # Reads and observations leave the write version.
    # A host access and a device access that write the first array move it,
    # and the second's stays.
    assert run(reference_domain, tmp_path, WRITTEN) == ["T", "F", "F", "F", "T"]


# A rank-two array of derived type bound with extents, cached on the second
# bind, and distinguished from a bind with different extents.
FIELD_EXTENTS = dedent("""\
    program field_extents
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type :: point
        real(c_double) :: x
        integer(c_int) :: tag
      end type
      type(resident_domain) :: owner
      type(point), target :: grid(2, 3)
      integer(c_int64_t) :: first, second, reshaped
      integer(c_size_t) :: stride
      grid%x = reshape([1, 2, 3, 4, 5, 6], [2, 3])
      stride = int(storage_size(grid) / 8, c_size_t)
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      first = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
        FORT_SCOPE_REAL64, .true., extents=[2_c_size_t, 3_c_size_t])
      second = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
        FORT_SCOPE_REAL64, .true., extents=[2_c_size_t, 3_c_size_t])
      reshaped = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
        FORT_SCOPE_REAL64, .true., extents=[3_c_size_t, 2_c_size_t])
      print '(l1)', first == second
      print '(l1)', first /= reshaped
      grid%x = 0
      call owner%observe_field(c_loc(grid(1, 1)%x), 6_c_size_t)
      print '(6f4.1)', grid%x
      call owner%close()
    end program
    """)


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
HOST_OBJECTS_STAMP = dedent("""\
    program host_objects_stamp
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      type :: point
        real(c_double) :: x
      end type
      type(resident_domain) :: owner
      type(point), target :: first(2), second(2)
      integer(c_int64_t) :: before, handle
      integer(c_size_t) :: bytes
      first%x = [1, 2]
      second%x = [3, 4]
      bytes = int(size(first) * (storage_size(first) / 8), c_size_t)
      call owner%begin_epoch(0_c_int, 1048576_c_size_t)
      before = owner%stamp
      call owner%host_objects(.true.)
      print '(i0)', owner%stamp - before
      before = owner%stamp
      call owner%host_objects(.true., c_loc(second), bytes)
      print '(i0)', owner%stamp - before
      handle = owner%bind_field(c_loc(first(1)%x), &
        int(storage_size(first) / 8, c_size_t), 2_c_size_t, FORT_SCOPE_REAL64, .false.)
      before = owner%stamp
      call owner%host_objects(.false., c_loc(first), bytes)
      print '(i0)', owner%stamp - before
      before = owner%stamp
      call owner%host_objects(.true., c_loc(second), bytes)
      print '(i0)', owner%stamp - before
      before = owner%stamp
      call owner%host_objects(.true., c_loc(first), bytes)
      print '(i0)', owner%stamp - before
      call owner%close()
    end program
    """)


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
