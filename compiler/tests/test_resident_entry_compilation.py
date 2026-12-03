"""Exported resident entries are compiled in process, exactly as the command line compiles them."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from compiler.ir import CompilationError
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compile_resident_entry,
    compiling_pool,
    export_resident_entries,
    pass_scalars_by_value,
)

ROOT = Path(__file__).resolve().parents[2]

SOURCE = """module grid
integer :: nx
real(8) :: dx
end module
module fields
use grid
contains
subroutine step(a,b)
real(8),intent(inout)::a(-1:),b(-1:)
integer::i
do i=1,nx
a(i)=a(i)+dx
enddo
end subroutine
subroutine carried(b)
real(8),intent(inout)::b(-1:)
integer::i
do i=2,nx
b(i)=b(i-1)+1
enddo
end subroutine
end module
"""


def export(tmp_path, procedures=("fields::step", "fields::carried")):
    source = tmp_path / "input.f90"
    source.write_text(SOURCE)
    result = export_resident_entries(
        [source], list(procedures), tmp_path / "exported"
    )
    assert not result["rejected"]
    return result


def test_supported_entries_are_written_and_a_rejected_span_stays_with_the_caller(
    tmp_path,
):
    exported = export(tmp_path)
    record = compile_resident_entries(exported, tmp_path / "entries")
    assert json.loads(
        (tmp_path / "entries/device-entries.json").read_text()
    ) == json.loads(json.dumps(record))
    (item,) = record["entries"]
    assert item["region"]["procedure"] == "fields::step"
    directory = Path(item["directory"])
    assert directory.name == item["region"]["source_identity"][:16]
    for name in (
        "shared_entry.cu",
        "shared_interface.f90",
        "runtime.hpp",
        "scoped_runtime.cu",
        "scoped_regions.hpp",
    ):
        assert (directory / name).is_file()
    report = json.loads((directory / "compiler-report.json").read_text())
    assert report["supported"]
    assert report["scoped"] == json.loads(json.dumps(item["entry"]))
    assert all(
        region["gpu_available"] for region in item["entry"]["region_execution"]
    )
    assert item["entry"]["argument_order"][:2] == ["context", "mode"]
    # The loop-carried nest is the compiler's rejection, with the span the caller keeps native.
    (rejection,) = record["rejected"]
    original = next(
        entry
        for entry in exported["entries"]
        if entry["procedure"] == "fields::carried"
    )
    assert (
        rejection["procedure"],
        rejection["first_line"],
        rejection["last_line"],
    ) == (
        "fields::carried",
        original["first_line"],
        original["last_line"],
    )
    assert "Cannot parallelize" in rejection["reason"]
    assert not (
        tmp_path / "entries" / original["source_identity"][:16]
    ).exists()


def test_entries_compiled_at_the_same_time_are_those_compiled_one_by_one(
    tmp_path,
):
    exported = export(tmp_path)
    pool = compiling_pool(2)
    try:
        records = [
            compile_resident_entries(exported, tmp_path / name, pool=using)
            for name, using in (("one", None), ("two", pool))
        ]
    finally:
        pool.shutdown()
    one, two = (
        json.dumps(record).replace(str(tmp_path / name), "@")
        for record, name in zip(records, ("one", "two"), strict=True)
    )
    assert one == two
    files = [
        sorted(
            (path.relative_to(tmp_path / name), path.read_bytes())
            for path in (tmp_path / name).rglob("*")
            if path.is_file() and path.name != "device-entries.json"
        )
        for name in ("one", "two")
    ]
    assert files[0] == files[1]


def test_in_process_compilation_writes_what_the_command_line_writes(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "direct"
    )
    command = [
        sys.executable,
        "-m",
        "compiler",
        "--input",
        entry["input_path"],
        "--kernel",
        entry["entry"],
        "--opt-level",
        "1",
        "--json",
        "--output-dir",
        str(tmp_path / "cli"),
        "--common-header",
        "runtime.hpp",
        "--host-threads",
        "4",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == json.loads(json.dumps(report))
    written = sorted(path.name for path in (tmp_path / "cli").iterdir())
    assert sorted(
        path.name for path in (tmp_path / "direct").iterdir()
    ) == sorted([*written, "compiler-report.json"])
    for name in written:
        assert (tmp_path / "direct" / name).read_bytes() == (
            tmp_path / "cli" / name
        ).read_bytes(), name


def test_an_entry_needs_a_positive_thread_budget(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    with pytest.raises(CompilationError, match="thread budget"):
        compile_resident_entry(
            entry["input_path"],
            entry["entry"],
            tmp_path / "invalid",
            host_threads=0,
        )
    assert not (tmp_path / "invalid").exists()


def test_lower_bounds_and_scalars_that_are_always_there_become_value_arguments(
    tmp_path,
):
    exported = export(tmp_path, ("fields::step",))
    rewritten = pass_scalars_by_value(exported, tmp_path / "values")
    (entry,) = rewritten["entries"]
    (original,) = exported["entries"]
    assert entry["value_inputs"] == ["fort_region_lb_a_1", "dx", "nx"]
    assert Path(entry["input_path"]).parent == tmp_path / "values"
    assert entry["original_numerical_input"]["path"] == original["input_path"]
    text = Path(entry["input_path"]).read_text()
    assert "integer, value, intent(in) :: fort_region_lb_a_1" in text
    assert "integer, value, intent(in) :: nx" in text
    assert "real(8), value, intent(in) :: dx" in text
    # Applying the pass to its own output changes nothing.
    (again,) = pass_scalars_by_value(rewritten, tmp_path / "again")["entries"]
    assert Path(again["input_path"]).read_text() == text
    # The rewritten entry still compiles and takes the scalars by value.
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    passing = {
        item["name"]: item["passing"]
        for item in report["scoped"]["scalar_parameters"]
    }
    assert passing == {
        "fort_region_lb_a_1": "value",
        "dx": "value",
        "nx": "value",
    }


LOWERED = """module stencil
integer :: n
contains
pure real(8) function centred(i, a, h)
integer, intent(in) :: i
real(8), contiguous, intent(in) :: a(-2:)
real(8), intent(in) :: h
centred = (a(i+1) - a(i-1)) / (2*h)
end function
pure real(8) function total(a)
real(8), contiguous, intent(in) :: a(-2:)
total = sum(a)
end function
subroutine slope(u, du, h)
real(8), contiguous, intent(in) :: u(0:)
real(8), contiguous, intent(inout) :: du(0:)
real(8), intent(in) :: h
integer :: i
do i = 1, n
du(i) = centred(i - 2, u, h)
enddo
end subroutine
subroutine scaled(u, du)
real(8), contiguous, intent(in) :: u(0:)
real(8), contiguous, intent(inout) :: du(0:)
integer :: i
do i = 1, n
du(i) = total(u)
enddo
end subroutine
end module
"""


def test_a_helper_whose_array_argument_has_a_lower_bound_is_copied_from_position_one(
    tmp_path,
):
    source = tmp_path / "stencil.f90"
    source.write_text(LOWERED)
    exported = export_resident_entries(
        [source], ["stencil::slope"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    helper = text[text.index("contains", text.index("contains") + 1) :]
    # The copied helper declares the array from one and shifts every element by the original lower bound.
    assert "a(:)" in helper.replace(" ", "").lower()
    assert "-2:" not in helper.replace(" ", "")
    compact = helper.replace(" ", "")
    assert "a((i+1)-(-2)+1)" in compact
    assert "a((i-1)-(-2)+1)" in compact
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert report["supported"]
    # A helper that uses such an array as a whole is not copied: its bounds would differ.
    (rejection,) = export_resident_entries(
        [source], ["stencil::scaled"], tmp_path / "whole"
    )["rejected"]
    assert "require element references" in rejection["reason"]


BOUNDED = """module m
contains
subroutine s(a, n)
real(8), intent(inout) :: a(:,:,:)
integer, intent(in) :: n(3)
integer :: i, j, k
do k = 1, n(3)
  do j = 1, n(2)
    do i = 1, n(1)
      a(i,j,k) = a(i,j,k) + 1
    end do
  end do
end do
end subroutine
end module
"""


def test_an_element_that_bounds_a_loop_is_passed_as_a_scalar(tmp_path):
    source = tmp_path / "bounded.f90"
    source.write_text(BOUNDED)
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    # Each bound, which the DO statement's control holds, is a scalar input that stands for its element.
    assert entry["spelled"] == {
        "m::s::fort_fixed_1": "n(3)",
        "m::s::fort_fixed_2": "n(2)",
        "m::s::fort_fixed_3": "n(1)",
    }
    text = Path(entry["input_path"]).read_text().lower()
    assert "do k = 1, fort_fixed_1" in text
    assert "n(3)" not in text
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]
    # The procedure's tree is as it was: a second export finds the same elements.
    (again,) = export_resident_entries([source], ["m::s"], tmp_path / "again")[
        "entries"
    ]
    assert again["spelled"] == entry["spelled"]


CONSTANTS = """module sgs
implicit none
integer, parameter :: knd = 8
contains
subroutine model(a, b)
real(knd), intent(in) :: a(:)
real(knd), intent(out) :: b(:)
integer :: i
do i = 1, size(a)
  call third(b(i), a(i))
end do
end subroutine
pure subroutine third(s, x)
real(knd), intent(out) :: s
real(knd), intent(in) :: x
integer, parameter :: wide = 8
real(wide), parameter :: pi_s = acos(-1._wide)
real(wide), parameter :: third_pi = pi_s / 3
s = real(cos(third_pi + x) + pi_s, knd)
end subroutine
end module
"""


def test_a_constant_of_a_called_procedure_is_evaluated_where_the_entry_is_called(
    tmp_path,
):
    source = tmp_path / "sgs.f90"
    source.write_text(CONSTANTS)
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = pass_scalars_by_value(exported, tmp_path / "values")["entries"]
    # Only Fortran evaluates ACOS: the call passes each constant as its initializer, in the constant's type.
    assert entry["spelled"] == {
        "sgs::third::pi_s": "real(ACOS(- 1._8), 8)",
        "sgs::third::third_pi": "real(real(ACOS(- 1._8), 8) / 3, 8)",
    }
    text = Path(entry["input_path"]).read_text()
    assert "acos" not in text.lower()
    assert "pi_s" not in text
    assert (
        text.count("real(8), value, intent(in) :: fort_region_parameter_") == 2
    )
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]
    # A name that may not be the intrinsic where the entry is called keeps the nest on the host.
    shadowed = tmp_path / "shadowed.f90"
    shadowed.write_text(
        CONSTANTS.replace(
            "integer :: i\n", "integer :: i\nreal(knd) :: acos(2)\n", 1
        )
    )
    (rejection,) = export_resident_entries(
        [shadowed], ["sgs::model"], tmp_path / "shadowed"
    )["rejected"]
    assert "not surely intrinsic" in rejection["reason"]


BRANCHES = """module sgs
implicit none
integer, parameter :: knd = 8
contains
subroutine model(visc, strain, n, m)
integer, intent(in) :: n, m
real(knd), intent(inout) :: visc(n, m)
real(knd), intent(in) :: strain(n, m)
real(knd) :: d
integer :: i, j
do j = 1, m  !$fort private(i, j, d)
  do i = 1, n
    if (strain(i, j) > 0) then
      d = strain(i, j) ** 2
      d = max(1._knd, d)
    else
      d = 0
    end if
    visc(i, j) = visc(i, j) + d
  end do
end do
end subroutine
end module
"""


def test_a_private_scalar_that_every_branch_sets_needs_no_first_value(tmp_path):
    source = tmp_path / "sgs.f90"
    source.write_text(BRANCHES)
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = pass_scalars_by_value(exported, tmp_path / "values")["entries"]
    text = Path(entry["input_path"]).read_text()
    # Nothing stands between the two loops, so both of them run in parallel.
    assert "DO j = 1, m\n  !$fort private(i, j, d)\n  DO i = 1, n\n" in text
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert "schedule fastest-first [i,j]" in report["execution_plan"]
    # Set in one branch only, it may be read as the loop's OpenMP directive left it: each iteration of that loop
    # gives it a value first, and that loop alone runs in parallel.
    partly = tmp_path / "partly.f90"
    partly.write_text(BRANCHES.replace("    else\n      d = 0\n", ""))
    exported = export_resident_entries(
        [partly], ["sgs::model"], tmp_path / "partly"
    )
    (entry,) = pass_scalars_by_value(exported, tmp_path / "partly-values")[
        "entries"
    ]
    assert (
        "DO j = 1, m\nd = 0\n  !$fort private(i, j, d)\n  DO i = 1, n\n"
        in Path(entry["input_path"]).read_text()
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "partly-entry"
    )
    assert "schedule fastest-first [j]" in report["execution_plan"]


LIMITS = """module limits
implicit none
contains
subroutine sweep(a, dir, closed)
real(8), intent(inout) :: a(:,:,:)
integer, intent(in) :: dir
logical, intent(in) :: closed
integer :: i, j, k, n(3)
n(1) = ubound(a, 1) - 1
n(2) = ubound(a, 2)
n(3) = ubound(a, 3)
do k = 1, n(3)
  do j = 1, n(2)
    if (closed) then
      do i = n(dir) + 1, ubound(a, 1)
        a(i, j, k) = 0
      end do
    end if
  end do
end do
{then}end subroutine
end module
"""


def test_a_short_array_of_limits_that_nests_only_read_reaches_them_whatever_reads_it_next(
    tmp_path,
):
    def entries(name, then):
        directory = tmp_path / name
        directory.mkdir()
        source = directory / "limits.f90"
        source.write_text(LIMITS.format(then=then))
        exported = export_resident_entries(
            [source], ["limits::sweep"], directory / "exported"
        )
        assert not exported["rejected"]
        (entry,) = pass_scalars_by_value(exported, directory / "values")[
            "entries"
        ]
        report = compile_resident_entry(
            entry["input_path"], entry["entry"], directory / "entry"
        )
        return Path(entry["input_path"]).read_text(), re.findall(
            r"schedule fastest-first \[(.*?)\]", report["execution_plan"]
        )

    # A host statement reads the array after the nest. The nest only reads it too, so it takes the values: the
    # bounds of the loops ahead of where its own copy is filled are the values themselves.
    text, schedules = entries("one", "a(1, 1, 1) = n(1)\n")
    assert (
        "DO k = 1, fort_region_value_5\n  DO j = 1, fort_region_value_4\nn(1) = fort_region_value_3\n"
        "n(2) = fort_region_value_4\nn(3) = fort_region_value_5\n    IF (closed) THEN\n"
        "      DO i = n(dir) + 1, "
    ) in text
    assert schedules == ["j,k"]
    # A second nest reads the element n(dir) in every iteration, so the one under the condition may be read
    # ahead of the nests like it: each element is a scalar of the entry, and nothing stands between the loops.
    text, schedules = entries(
        "both",
        "do k = 1, n(3)\n  do j = 1, n(2)\n    do i = 1, n(dir)\n"
        "      a(i, j, k) = 2 * a(i, j, k)\n    end do\n  end do\nend do\n",
    )
    assert " n(" not in text
    assert "      DO i = fort_fixed_3 + 1, " in text
    assert "    DO i = 1, fort_fixed_3\n" in text
    assert schedules == ["j,k", "i,j,k"]
