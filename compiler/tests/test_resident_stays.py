"""Host code that runs while a stay is open is looked at, wherever the stay was opened: in the source or by an edit,
in the procedure that runs it or in one that it calls."""

import json
import os
import re
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.directives import stay_holders
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

WORK = """module work
implicit none
contains
subroutine scale(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 2 * x(i) + 1
end do
end subroutine
! The stay it opens goes on in its caller.
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
!$fort enter
call scale(x, n)
end subroutine
end module
"""

MAIN = """program main
use work
implicit none
real(8), allocatable :: x(:)
integer :: k
allocate(x(100))
x = 1
do k = 1, 3
  call step(x, 100)
  ! Host code of the caller, in the stay: the device has the newest values of x.
  x(1:50) = x(1:50) + 1
end do
!$fort leave
print '(es25.17)', sum(x)
!$fort close
end program
"""


def test_the_procedures_that_open_a_stay_are_found_by_their_directives():
    stays = stay_holders(
        [
            WORK,
            MAIN.replace(
                "allocate(x(100))\n", "allocate(x(100))\n!$fort stay\n"
            ),
        ]
    )
    assert stays.entering == {"work::step"}
    assert stays.staying == {"$program::main"}


def _audited(tmp_path, work, main, **options):
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(work)
    source.write_text(main)
    prepared = prepare(
        ResidentProject(
            (module, source), Selection(("work::scale",)), **options
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    return {
        item["text"].strip(): (
            item["procedure"],
            item["access"],
            item["arrays"],
        )
        for item in prepared["audit"]
    }


def test_host_code_of_a_caller_runs_in_the_stay_its_callee_opened(tmp_path):
    audit = _audited(tmp_path, WORK, MAIN)
    # The caller hands x to a call in which entries run: x may be on the device when its statement runs.
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_runs_in_a_stay_that_an_edit_opens(tmp_path):
    def edit(texts):
        return {
            path: text.replace(
                "call scale(x, n)", "!$fort enter\ncall scale(x, n)"
            )
            for path, text in texts.items()
            if "call scale(x, n)" in text
        }

    audit = _audited(
        tmp_path, WORK.replace("!$fort enter\n", ""), MAIN, edit=edit
    )
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_outside_every_stay_is_not_looked_at(tmp_path):
    work = WORK.replace("!$fort enter\n", "")
    audit = _audited(
        tmp_path,
        work,
        MAIN.replace("!$fort leave\n", "").replace("!$fort close\n", ""),
    )
    assert audit == {}


@pytest.mark.cuda
def test_host_code_in_a_stay_opened_by_a_callee_sees_and_leaves_the_newest_values(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(WORK)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("work::scale",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 3
    )


REACHED = """module grid
implicit none
contains
subroutine smooth(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 2, n
  x(i) = x(i) + 0.5d0 * x(i - 1)
end do
end subroutine
subroutine relax(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 0.25d0 * x(i)
end do
call smooth(x, n)
end subroutine
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = x(i) + 1
end do
call relax(x, n)
end subroutine
! Its loop holds entries only once what it calls is selected.
subroutine stages(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: k
do k = 1, 3
  call relax(x, n)
end do
end subroutine
end module
"""


def test_a_selection_reaches_from_a_procedure_to_all_it_calls(tmp_path):
    source = tmp_path / "grid.f90"
    source.write_text(REACHED)
    named = prepare(
        ResidentProject((source,), Selection(("grid::step",))),
        tmp_path / "named",
        fortran=required_fortran(),
    )
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("step",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    # Named alone, step compiles its own nest; relax and smooth are followed, and their nests stay on the host.
    assert (named["selection"]["entries"], named["followed"]) == (
        1,
        ["grid::relax", "grid::smooth"],
    )
    # Reached from step, relax and what it calls are selected: smooth's carried loop is rejected where it stands.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert [item["procedure"] for item in reached["selection"]["rejected"]] == [
        "grid::smooth"
    ]
    # A loop of the root calls relax: relax launches entries once selected, so the loop holds them, and relax
    # and smooth are selected.
    staged = prepare(
        ResidentProject((source,), Selection((), reach=("stages",))),
        tmp_path / "staged",
        fortran=required_fortran(),
    )
    assert (staged["selection"]["entries"], staged["followed"]) == (1, [])
    # The loop of the root runs around relax's entries on the host.
    assert sorted(
        item["procedure"] for item in staged["selection"]["rejected"]
    ) == ["grid::smooth", "grid::stages"]


SUMS = """module sums
implicit none
real(8), allocatable :: a(:), b(:)
contains
! Made for the threads of a construct elsewhere.
subroutine add(x, y)
real(8), intent(inout) :: x(:)
real(8), intent(in) :: y(:)
integer :: i
!$omp do
do i = 1, size(x)
  x(i) = x(i) + y(i)
end do
!$omp end do
end subroutine
subroutine stage()
!$omp parallel
call add(a, b)
!$omp end parallel
end subroutine
subroutine advance()
integer :: i
do i = 1, size(b)
  b(i) = 0.5d0 * b(i) + 1
end do
call stage()
end subroutine
end module
"""

# A procedure the selection does not reach, whose threads call add.
TALLY = """module tally
use sums
implicit none
contains
subroutine count()
!$omp parallel
call add(b, a)
!$omp end parallel
end subroutine
end module
"""

SUMS_MAIN = """program main
use sums
implicit none
integer :: k, i
allocate(a(64), b(64))
do i = 1, 64
  a(i) = 0.1d0 * i
  b(i) = 1
end do
!$fort enter
do k = 1, 4
  call advance()
end do
!$fort leave
print '(2es25.17)', sum(a), sum(b)
!$fort close
end program
"""


def _procedure_text(text, name):
    return text[
        text.index(f"subroutine {name}") : text.index(
            "end subroutine", text.index(f"subroutine {name}")
        )
    ]


def test_a_selection_reaches_into_what_the_threads_of_a_construct_it_reaches_call(
    tmp_path,
):
    source = tmp_path / "sums.f90"
    source.write_text(SUMS)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/sums.f90").read_text()
    # stage is selected, so one thread runs its construct; add, which only stage calls, is selected with it and
    # its loop is an entry.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert "!$omp" not in _procedure_text(text, "stage")
    assert "!$omp" not in _procedure_text(text, "add")


def test_a_selection_leaves_to_threads_what_threads_elsewhere_call(tmp_path):
    source, other = tmp_path / "sums.f90", tmp_path / "tally.f90"
    source.write_text(SUMS)
    other.write_text(TALLY)
    reached = prepare(
        ResidentProject((source, other), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/sums.f90").read_text()
    # The threads of count call add too: add keeps its directive, and its loop stays theirs.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in _procedure_text(text, "add")


NOISE = """module noise
!$ use omp_lib
implicit none
real(8), allocatable :: a(:), b(:)
contains
! Each thread adds a value of its own: which team runs it changes what it computes.
subroutine stir(x)
real(8), intent(inout) :: x(:)
integer :: i, tid
tid = 0
!$ tid = omp_get_thread_num()
!$omp do
do i = 1, size(x)
  x(i) = x(i) + tid
end do
!$omp end do
end subroutine
subroutine mix()
!$omp parallel
call stir(a)
!$omp end parallel
end subroutine
subroutine advance()
integer :: i
do i = 1, size(b)
  b(i) = 0.5d0 * b(i) + 1
end do
call mix()
end subroutine
end module
"""


def test_a_selection_leaves_to_its_team_what_asks_which_thread_runs_it(
    tmp_path,
):
    source = tmp_path / "noise.f90"
    source.write_text(NOISE)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/noise.f90").read_text()
    # One thread would compute what stir computes with the thread numbers of a team: stir, and mix, whose
    # construct runs it, keep their directives, and only advance's loop is an entry.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in _procedure_text(text, "stir")
    assert "!$omp parallel" in _procedure_text(text, "mix")


PLANES = """module planes
!$ use omp_lib
implicit none
type :: inlet
  real(8), allocatable :: plane(:,:), noise(:,:)
end type
type(inlet) :: g
real(8), allocatable :: f(:,:,:)
interface set
  module procedure set_2d, set_3d
end interface
contains
subroutine set_2d(to, from)
real(8), intent(out) :: to(:,:)
real(8), intent(in) :: from
integer :: j
!$omp parallel do
do j = 1, size(to, 2)
  to(:, j) = from
end do
!$omp end parallel do
end subroutine
subroutine set_3d(to, from)
real(8), intent(out) :: to(:,:,:)
real(8), intent(in) :: from
integer :: k
!$omp parallel do
do k = 1, size(to, 3)
  to(:, :, k) = from
end do
!$omp end parallel do
end subroutine
! Made for a team: each thread adds a value of its own.
subroutine generate(h)
class(inlet), intent(inout) :: h
integer :: j, tid
tid = 0
!$ tid = omp_get_thread_num()
call set(h % plane, 0d0)
! An argument whose type only the function of it tells.
call set(h % noise, exp(-0.5d0 * tid))
!$omp do
do j = 1, size(h % noise, 2)
  h % noise(:, j) = h % noise(:, j) + tid
end do
!$omp end do
end subroutine
subroutine generator_step()
!$omp parallel
call generate(g)
!$omp end parallel
end subroutine
subroutine advance()
call set(f, 1d0)
call generator_step()
end subroutine
end module
"""


def test_a_generic_call_with_a_component_reaches_the_specific_procedure_its_arguments_choose(
    tmp_path,
):
    source = tmp_path / "planes.f90"
    source.write_text(PLANES)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/planes.f90").read_text()
    # The team of generator_step calls set_2d, which keeps its directive; set_3d, which advance calls, is an
    # entry.
    assert reached["selection"]["entries"] == 1
    assert "!$omp parallel do" in _procedure_text(text, "set_2d")
    assert "!$omp" not in _procedure_text(text, "set_3d")


POINTS = """module points
implicit none
real(8), allocatable :: a(:), w(:)
contains
subroutine clear(x)
real(8), intent(out) :: x(:)
integer :: i
do i = 1, size(x)
  x(i) = 0
end do
end subroutine
! A loop over points: the host runs it as one piece of host code, and nothing in it asks for arrays again.
subroutine weigh()
integer :: i
do i = 1, size(w)
  if (w(i) < 0) call clear(a)
end do
end subroutine
subroutine advance()
call clear(a)
call weigh()
end subroutine
end module
"""


def test_a_selection_reaches_what_it_calls_where_entries_run_wherever_else_it_is_called(
    tmp_path,
):
    source = tmp_path / "points.f90"
    source.write_text(POINTS)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    # advance calls clear where entries may run: clear is selected, and its loop is an entry. That the loop of
    # weigh calls it too, as host code, changes nothing about that.
    assert (reached["selection"]["entries"], reached["followed"]) == (1, [])


FRAMES = """module frames
implicit none
type :: frame
  integer :: every = 1, written = 0
contains
  procedure :: save => frame_save
end type
type(frame), allocatable :: domains(:)
real(8), allocatable :: u(:)
contains
subroutine frame_save(this, field, step)
class(frame), intent(inout) :: this
real(8), intent(in) :: field(:)
integer, intent(in) :: step
integer :: due
due = this%written
do while ((due + 1) * this%every <= step)
  due = due + 1
end do
if (due > this%written) then
  this%written = due
  print '(i4,es25.17)', step, sum(field)
end if
end subroutine
! A loop over the frames that a step saves, each by its own procedure.
subroutine save_frames(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(domains)
  call domains(i)%save(u, step)
end do
end subroutine
subroutine advance(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call save_frames(step)
end subroutine
end module
"""


def test_a_selection_reaches_what_a_loop_over_objects_calls_of_each(tmp_path):
    source = tmp_path / "frames.f90"
    source.write_text(FRAMES)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/frames.f90").read_text()
    # The loop of save_frames runs as often as there are frames, not as the field is large: frame_save is
    # selected, and asks for the field only where a frame is due.
    assert reached["selection"]["entries"] == 1
    assert "resident" not in _procedure_text(text, "save_frames")
    saving = _procedure_text(text, "frame_save")
    assert (
        saving.index("if (due > this%written)")
        < saving.index("resident%observe")
        < saving.index("sum(field)")
    )


FRAMES_MAIN = """program main
use frames
implicit none
integer :: step, i
allocate(domains(1), u(64))
domains(1)%every = 2
do i = 1, 64
  u(i) = cos(0.1d0 * i)
end do
!$fort enter
do step = 1, 4
  call advance(step)
end do
!$fort leave
print '(es25.17)', sum(u)
!$fort close
end program
"""


@pytest.mark.cuda
def test_a_field_comes_back_only_for_the_frames_that_are_due(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "frames.f90", tmp_path / "main.f90"
    module.write_text(FRAMES)
    source.write_text(FRAMES_MAIN)
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    # Of four steps, the second and the fourth save a frame: the field comes back for those alone. When the stay
    # is left, the host holds its newest values already.
    assert (
        sum(
            line.startswith("FORT_SCOPED download ")
            for line in trace.splitlines()
        )
        == 2
    )


# Writers as ELMM's frames are: each fills a buffer of its own and hands it to a procedure that C may call as well,
# on a thread of its own, and keeps the times of what it wrote in a series that grows by a copy.
WRITERS = """module writers
use iso_c_binding
implicit none
type, abstract :: writer
  integer :: every = 1, written = 0
  real(8), allocatable :: times(:)
contains
  procedure :: save => writer_save
  procedure(filling), deferred :: fill
  procedure(saving), deferred :: dosave
end type
abstract interface
  subroutine filling(this, field)
    import :: writer
    class(writer), intent(inout) :: this
    real(8), intent(in) :: field(:)
  end subroutine
  subroutine saving(this)
    import :: writer
    class(writer), target, intent(inout) :: this
  end subroutine
end interface
type, extends(writer) :: sums
  real(4), allocatable :: buffer(:)
contains
  procedure :: fill => sums_fill
  procedure :: dosave => sums_dosave
end type
! Writes through its parent's writer, and names no array of its own.
type, extends(sums) :: echoes
contains
  procedure :: dosave => echoes_dosave
end type
type(sums), allocatable :: outputs(:)
real(8), allocatable :: u(:)
type(c_funptr) :: handler = c_null_funptr
contains
subroutine append(series, k, value)
real(8), allocatable, intent(inout) :: series(:)
integer, intent(in) :: k
real(8), intent(in) :: value
real(8), allocatable :: grown(:)
if (k > ubound(series, 1)) then
  allocate(grown(2 * k))
  grown(1:size(series)) = series
  call move_alloc(grown, series)
end if
series(k) = value
end subroutine
subroutine writer_save(this, field, step)
class(writer), target, intent(inout) :: this
real(8), intent(in) :: field(:)
integer, intent(in) :: step
integer :: due
due = this%written
do while ((due + 1) * this%every <= step)
  due = due + 1
end do
if (due > this%written) then
  this%written = due
  if (.not. allocated(this%times)) allocate(this%times(1))
  call append(this%times, due, real(step, 8))
  call this%fill(field)
  call this%dosave()
end if
end subroutine
subroutine sums_fill(this, field)
class(sums), intent(inout) :: this
real(8), intent(in) :: field(:)
this%buffer = real(field, 4)
end subroutine
subroutine sums_dosave(this)
class(sums), target, intent(inout) :: this
select type (it => this)
type is (sums)
  call write_sums(c_loc(it))
end select
end subroutine
subroutine echoes_dosave(this)
class(echoes), target, intent(inout) :: this
associate (it => this%sums)
  call write_sums(c_loc(it))
end associate
end subroutine
recursive subroutine write_sums(pointer) bind(C)
type(c_ptr), value :: pointer
type(sums), pointer :: this
call c_f_pointer(pointer, this)
this%times(this%written) = -this%times(this%written)
print '(i4,2es16.8)', this%written, this%times(this%written), sum(this%buffer)
end subroutine
subroutine start_writers()
handler = c_funloc(write_sums)
end subroutine
subroutine save_all(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(outputs)
  call outputs(i)%save(u, step)
end do
end subroutine
subroutine advance(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call save_all(step)
end subroutine
end module
"""

WRITERS_MAIN = """program main
use writers
implicit none
integer :: step, i
allocate(outputs(1), u(64))
outputs(1)%every = 2
call start_writers()
do i = 1, 64
  u(i) = cos(0.1d0 * i)
end do
!$fort enter
do step = 1, 4
  call advance(step)
end do
!$fort leave
print '(es25.17)', sum(u)
!$fort close
end program
"""


def test_writers_that_save_now_and_then_keep_the_stay_open(tmp_path):
    source = tmp_path / "writers.f90"
    source.write_text(WRITERS)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/writers.f90").read_text()
    # Nothing a writer does ends the stay: the calls it makes come to no entry.
    assert [
        finding["text"]
        for finding in reached["audit"]
        if finding["access"] == "leave"
    ] == []
    assert "resident" not in _procedure_text(text, "save_all")
    # C may call write_sums, on a thread of its own: it is not selected, and nothing in it asks the domain.
    assert "resident" not in _procedure_text(text, "write_sums")


HANDED_TO_C = """module reports
use iso_c_binding
implicit none
real(8), allocatable :: a(:)
type(c_funptr) :: handler = c_null_funptr
contains
recursive subroutine report() bind(C)
print '(es25.17)', sum(a)
end subroutine
subroutine start()
handler = c_funloc(report)
end subroutine
subroutine advance()
integer :: i
do i = 1, size(a)
  a(i) = 0.5d0 * a(i) + 1
end do
call report()
end subroutine
end module
"""


def test_a_selection_leaves_to_the_host_what_c_may_call(tmp_path):
    source = tmp_path / "reports.f90"
    source.write_text(HANDED_TO_C)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    text = (tmp_path / "reached/sources/reports.f90").read_text()
    # C may call report on a thread of its own, at any time: it is not selected, and nothing in it asks the
    # domain. Its call from advance gets the array report reads.
    assert "resident" not in _procedure_text(text, "report")
    assert [
        (finding["text"], finding["arrays"]) for finding in reached["audit"]
    ] == [("CALL report", ["a"])]


@pytest.mark.cuda
def test_writers_bring_back_what_they_write_when_they_write_it(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "writers.f90", tmp_path / "main.f90"
    module.write_text(WRITERS)
    source.write_text(WRITERS_MAIN)
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    lines = trace.splitlines()
    # The stay is entered once and stays open through every step: its storage has one generation.
    assert (
        max(int(value) for value in re.findall(r"\bgeneration=(\d+)", trace))
        == 1
    )
    # The field comes back for each of the two frames that are due, and an element of the series of times once,
    # after the series grew by a copy on the device.
    assert sum(line.startswith("FORT_SCOPED download ") for line in lines) == 3


@pytest.mark.cuda
def test_what_the_threads_of_a_reached_construct_call_runs_on_the_device(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "sums.f90", tmp_path / "main.f90"
    module.write_text(SUMS)
    source.write_text(SUMS_MAIN)
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=2)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    # Both loops of every step run on the device.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 8
    )


def test_an_entry_has_the_same_names_wherever_it_is_prepared(tmp_path):
    names = []
    for place in ("one", "elsewhere/two"):
        directory = tmp_path / place
        directory.mkdir(parents=True)
        source = directory / "grid.f90"
        source.write_text(REACHED)
        prepared = prepare(
            ResidentProject(
                (source,), Selection(("grid::step", "grid::relax"))
            ),
            directory / "prepared",
            fortran=required_fortran(),
        )
        packages = json.loads(
            (directory / "prepared/packages.json").read_text()
        )
        names.append(
            sorted(
                item["entry"]["fortran_module"]
                for package in packages
                for item in package["entries"]
            )
        )
        assert len(names[-1]) == prepared["selection"]["entries"] == 2
    assert names[0] == names[1]


# A writer that reaches the buffer it writes out through a C address: no access can name that buffer.
ADDRESSED = """module addressed
use iso_c_binding
implicit none
type frame
  real(4), allocatable :: buffer(:)
end type
type(frame), target :: last
real(8), allocatable :: u(:)
contains
subroutine fill(this, field)
type(frame), intent(inout) :: this
real(8), intent(in) :: field(:)
integer :: i
do i = 1, size(field)
  this%buffer(i) = real(field(i), 4)
end do
end subroutine
recursive subroutine write_frame(pointer) bind(C)
type(c_ptr), value :: pointer
type(frame), pointer :: this
call c_f_pointer(pointer, this)
print '(es16.8)', sum(this%buffer)
end subroutine
subroutine advance()
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call fill(last, u)
call write_frame(c_loc(last))
end subroutine
end module
"""


def test_a_buffer_that_host_code_reaches_through_an_address_stays_on_the_host(
    tmp_path,
):
    source = tmp_path / "addressed.f90"
    source.write_text(ADDRESSED)
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=required_fortran(),
    )
    # Kept on the device, the buffer would bring every value back wherever write_frame runs. The fill stays on
    # the host, and the call of the writer needs nothing.
    assert reached["selection"]["entries"] == 1
    assert [item["procedure"] for item in reached["selection"]["rejected"]] == [
        "addressed::fill"
    ]
    assert "frame%buffer" in reached["selection"]["rejected"][0]["reason"]
    assert [
        finding["access"]
        for finding in reached["audit"]
        if finding["access"] != "arrays"
    ] == []


ADDRESSED_MAIN = """program main
use addressed
implicit none
integer :: step, i
allocate(u(16), last%buffer(16))
do i = 1, 16
  u(i) = sin(0.5d0 * i)
end do
!$fort enter
do step = 1, 3
  call advance()
end do
!$fort leave
print '(es25.17)', sum(u)
!$fort close
end program
"""


@pytest.mark.cuda
def test_a_buffer_that_host_code_reaches_through_an_address_has_its_values_there(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "addressed.f90", tmp_path / "main.f90"
    module.write_text(ADDRESSED)
    source.write_text(ADDRESSED_MAIN)
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert outputs[0].stdout == outputs[1].stdout
    # One stay throughout: nothing brings every value back.
    assert (
        max(
            int(value)
            for value in re.findall(r"\bgeneration=(\d+)", outputs[0].stderr)
        )
        == 1
    )
