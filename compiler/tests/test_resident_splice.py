"""Compiled resident entries are called from the source spans they replace."""

import json
import subprocess
from hashlib import sha256

import pytest

from compiler.resident.storage import addressable_arrays
from compiler.scopes.resident_splice import splice_resident_entries
from compiler.tests.resident_application_support import required_fortran

SOURCE = """subroutine update(u, mask, n)
  u=1
  mask=0
  n=n+1
end subroutine
"""


def package(tmp_path, *, rejected=()):
    source = tmp_path / "example.f90"
    source.write_text(SOURCE)
    region = {
        "source": str(source),
        "first_line": 2,
        "last_line": 2,
        "procedure": "example::update",
        "resources": [
            {"resource": "argument::u", "name": "u", "type": "real", "kind": 8},
            {
                "resource": "argument::mask",
                "name": "mask",
                "type": "integer",
                "kind": 4,
            },
            {
                "resource": "argument::n",
                "name": "n",
                "type": "integer",
                "kind": 4,
            },
        ],
        "parameters": [
            {
                "resource": "argument::u",
                "name": "u",
                "rank": 3,
                "lower_bound_dimension": None,
            },
            {
                "resource": "argument::u",
                "name": "u_lb_2",
                "rank": 0,
                "lower_bound_dimension": 2,
            },
            {
                "resource": "argument::mask",
                "name": "mask",
                "rank": 3,
                "lower_bound_dimension": None,
            },
            {
                "resource": "argument::n",
                "name": "n",
                "rank": 0,
                "lower_bound_dimension": None,
            },
        ],
        "runtime_guards": ["n > 2"],
    }
    entry = {
        "fortran_module": "fort_example",
        "argument_order": ["context", "mode", "u", "u_lb_2", "mask", "n"],
    }
    return source, {
        "source_inputs": {str(source): sha256(source.read_bytes()).hexdigest()},
        "entries": [{"region": region, "entry": entry}],
        "rejected": list(rejected),
    }


def test_a_compiled_span_becomes_a_guarded_entry_call_with_the_original_as_fallback(
    tmp_path,
):
    source, compiled = package(tmp_path)
    result = splice_resident_entries([compiled], tmp_path / "generated")
    assert (
        json.loads((tmp_path / "generated/source-edits.json").read_text())
        == result
    )
    (record,) = result["sources"]
    assert record["original"]["path"] == str(source)
    assert record["region_count"] == 1
    generated = (tmp_path / "generated/example.f90").read_text()
    lines = generated.splitlines()
    # Everything outside the span is untouched.
    assert lines[0] == "subroutine update(u, mask, n)"
    assert lines[-3:] == ["  mask=0", "  n=n+1", "end subroutine"]
    assert (
        "      use fort_resident_application, only: resident, resident_require"
        in lines
    )
    assert "      use fort_example, only: fort_device_run => run" in lines
    assert "      integer(c_int64_t) :: fort_handle_u,fort_handle_mask" in lines
    # Where the nest is not of the shape the entry was compiled for, the original statement runs.
    guard = lines.index("      if (fort_resident) fort_resident = n > 2")
    assert lines[guard + 1] == "      if (fort_resident) then"
    assert "error stop" not in generated
    assert (
        "fort_handle_u=resident%bind_real64(u,lbound(u),.true., &\n          origin='example::update::u',tolerant=.true.)"
        in generated
    )
    assert (
        "fort_handle_mask=resident%bind_integer32(mask,lbound(mask),.true., &\n          origin='example::update::mask',tolerant=.true.)"
        in generated
    )
    # Arrays pass as handles, lower bounds as inquiries and scalars by name, in the entry's order.
    call = generated.split("call resident_require(fort_device_run( &\n", 1)[
        1
    ].split("))", 1)[0]
    assert [argument.strip() for argument in call.split(", &\n")] == [
        "resident%context",
        "FORT_SCOPE_GPU",
        "fort_handle_u",
        "lbound(u,2)",
        "fort_handle_mask",
        "n",
    ]
    # The original statement runs where the domain is not active, and where an array could not be kept as it
    # is bound here. With no record of what it does as host code, every value comes back first.
    active = lines.index("      fort_resident = resident%active")
    assert lines[lines.index("      else", active) + 1 :][:2] == [
        "        if (resident%active) call resident%publish()",
        "  u=1",
    ]


def test_where_the_device_does_not_run_an_entry_its_statements_get_what_they_need_as_host_code(
    tmp_path,
):
    source, compiled = package(tmp_path)
    region = compiled["entries"][0]["region"]
    region["fallback"] = {
        "kind": "Block_Nonlabel_Do_Construct",
        "leaves": False,
        "calls": [],
        "arrays": [
            {
                "name": "u",
                "resource": "argument::u",
                "type": "real",
                "kind": 8,
                "rank": 3,
                "field": False,
                "exists": [],
                "access": "write",
            },
            {
                "name": "mask",
                "resource": "argument::mask",
                "type": "integer",
                "kind": 4,
                "rank": 3,
                "field": False,
                "exists": [],
                "access": "read",
            },
        ],
    }
    splice_resident_entries([compiled], tmp_path / "generated")
    lines = (tmp_path / "generated/example.f90").read_text().splitlines()
    fallback = lines[lines.index("      else") + 1 :]
    assert fallback[: fallback.index("  u=1") + 1] == [
        "        block",
        "          use fort_resident_application, only: resident",
        "          logical :: fort_host",
        "          fort_host = resident%active",
        "          if (fort_host) call resident%observe([ &",
        "              resident%held(mask)])",
        "          if (fort_host) call resident%host_takes([ &",
        "              resident%held(u)])",
        "        end block",
        "  u=1",
    ]
    # Where entries run in what the statements call, the stay ends; where what they reach is not known, every
    # value comes back.
    for judged, action in (
        ({**region["fallback"], "leave": True}, "end_epoch"),
        ({**region["fallback"], "publish": True}, "publish"),
    ):
        region["fallback"] = judged
        splice_resident_entries([compiled], tmp_path / action)
        text = (tmp_path / action / "example.f90").read_text()
        assert (
            f"      else\n        if (resident%active) call resident%{action}()\n  u=1\n"
            in text
        )


def test_a_rejected_span_publishes_first_unless_the_caller_supplies_its_text(
    tmp_path,
):
    source = str(tmp_path / "example.f90")
    rejected = [
        {
            "procedure": "example::update",
            "source": source,
            "first_line": line,
            "last_line": line,
            "reason": "unsupported",
        }
        for line in (3, 4)
    ]
    _source, compiled = package(tmp_path, rejected=rejected)
    seen = []

    def native(region, original):
        seen.append((region["first_line"], original))
        return (
            "  ! kept by the caller\n" + original
            if region["first_line"] == 4
            else None
        )

    result = splice_resident_entries(
        [compiled], tmp_path / "generated", native=native
    )
    assert result["sources"][0]["region_count"] == 3
    assert sorted(seen) == [(3, "  mask=0\n"), (4, "  n=n+1\n")]
    generated = (tmp_path / "generated/example.f90").read_text()
    assert (
        "    block\n      use fort_resident_application, only: resident\n      if (resident%active) call resident%publish()\n"
        "  mask=0\n    end block\n"
    ) in generated
    assert "  ! kept by the caller\n  n=n+1\nend subroutine\n" in generated
    assert generated.count("publish()") == 2


def test_changed_sources_overlaps_and_unknown_array_types_are_refused(tmp_path):
    source, compiled = package(tmp_path)
    overlapping = {
        **compiled,
        "rejected": [
            {
                "procedure": "example::update",
                "source": str(source),
                "first_line": 2,
                "last_line": 3,
                "reason": "unsupported",
            }
        ],
    }
    with pytest.raises(ValueError, match="Overlapping"):
        splice_resident_entries([overlapping], tmp_path / "overlap")
    compiled["entries"][0]["region"]["resources"][0]["kind"] = 16
    with pytest.raises(ValueError, match="Unsupported resident array ABI"):
        splice_resident_entries([compiled], tmp_path / "abi")
    compiled["entries"][0]["region"]["resources"][0]["kind"] = 8
    # Two sources of one name, from two directories: neither is written in the other's place.
    (tmp_path / "other").mkdir()
    _other, elsewhere = package(tmp_path / "other")
    with pytest.raises(ValueError, match="share the name example.f90"):
        splice_resident_entries([compiled, elsewhere], tmp_path / "named")
    source.write_text(SOURCE + "! edited\n")
    with pytest.raises(ValueError, match="source changed"):
        splice_resident_entries([compiled], tmp_path / "changed")


def test_bindable_arrays_get_target_and_everything_else_is_left_alone():
    text = """module fields
  real(8), allocatable :: u(:,:,:)
  real(8), dimension(4) :: weights
  integer :: count
  real(8), parameter :: table(2) = [1.0d0, 2.0d0]
  real(8), pointer :: view(:)
  type box
    real(8) :: corners(8)
  end type
contains
  subroutine step(a, n)
    real(8), intent(inout) :: a(:)
    integer, intent(in) :: n
    real(8) :: local(3)
    real(8), allocatable :: work(:)
  end subroutine
end module
"""
    changed = addressable_arrays(text)
    for declared in (
        "REAL(KIND = 8), ALLOCATABLE, TARGET :: u(:, :, :)",
        "REAL(KIND = 8), DIMENSION(4), TARGET :: weights",
        "REAL(KIND = 8), INTENT(INOUT), TARGET :: a(:)",
        "REAL(KIND = 8), ALLOCATABLE, TARGET :: work(:)",
    ):
        assert declared in changed, declared
    for untouched in (
        "  integer :: count\n",
        "  real(8), parameter :: table(2) = [1.0d0, 2.0d0]\n",
        "  real(8), pointer :: view(:)\n",
        "    real(8) :: corners(8)\n",
        "    integer, intent(in) :: n\n",
        "    real(8) :: local(3)\n",
    ):
        assert untouched in changed, untouched
    assert addressable_arrays(changed) == changed


INTERFACES = """module solver
  real(8), allocatable :: residual(:)
  abstract interface
    subroutine boundary(a)
      real(8), intent(inout) :: a(:)
    end subroutine
  end interface
  interface
    subroutine library(a, n) bind(C)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
    end subroutine
  end interface
contains
  subroutine relax(a, bound, finish)
    real(8), intent(inout) :: a(:)
    procedure(boundary) :: bound
    interface
      subroutine finish(a)
        real(8), intent(inout) :: a(:)
      end subroutine
    end interface
    call bound(a)
    call finish(a)
    call library(a, size(a))
  end subroutine
end module
"""

CONFORMING = """module walls
  use solver, only: relax
  real(8), allocatable :: heights(:)
contains
  subroutine no_slip(a)
    real(8), intent(inout) :: a(:)
    a(1) = 0
  end subroutine
  subroutine step(a)
    real(8), intent(inout) :: a(:)
    call relax(a, no_slip, mirrored)
  contains
    subroutine mirrored(a)
      real(8), intent(inout) :: a(:)
      a(size(a)) = a(1)
    end subroutine
  end subroutine
end module
"""


def test_a_dummy_array_gets_target_from_its_declaration_in_whichever_source(
    tmp_path,
):
    # The source whose arrays are bound declares the interfaces; another holds the procedures that conform.
    solver, walls = (
        addressable_arrays(INTERFACES),
        addressable_arrays(CONFORMING, own=False),
    )
    assert solver.count("REAL(KIND = 8), INTENT(INOUT), TARGET :: a(:)") == 3
    assert "REAL(KIND = 8), ALLOCATABLE, TARGET :: residual(:)" in solver
    # A body that describes an external procedure is that procedure's, which is defined without the attribute.
    assert "      real(8), intent(inout) :: a(n)\n" in solver
    assert walls.count("REAL(KIND = 8), INTENT(INOUT), TARGET :: a(:)") == 3
    assert "  real(8), allocatable :: heights(:)\n" in walls
    fortran = required_fortran()
    for name, text in (("solver.f90", solver), ("walls.f90", walls)):
        (tmp_path / name).write_text(text)
        result = subprocess.run(
            [fortran, "-fsyntax-only", name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "line", ["if (n > 0) a(1) = 1; n = n + 1", "10 if (n > 0) a(1) = 1"]
)
def test_the_access_of_a_one_line_if_goes_inside_its_condition_unless_it_is_labelled(
    tmp_path, line
):
    # Inside the condition the access writes the IF anew, which would lose its label. A statement that shared
    # its line stands on a line of its own once the source is prepared, and is no part of the IF.
    from compiler.resident.project import ResidentProject, Selection, prepare

    source = tmp_path / "m.f90"
    source.write_text(
        "module m\nimplicit none\ncontains\nsubroutine s(a, n)\ninteger :: n, i\nreal :: a(10)\n"
        f"do i = 1, 10\n  a(i) = a(i) + 1\nend do\n{line}\nend subroutine\nend module\n"
    )
    prepare(
        ResidentProject((source,), Selection(("m::s",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = (tmp_path / "prepared/sources/m.f90").read_text()
    # The array is taken before the statement, and nothing is handed back after it. The loop's entry takes
    # it as well where the loop runs on the host.
    assert "host_modify" not in text
    statement = text[text.rindex("end do\n") :]
    if line.startswith("10"):
        assert statement.index("host_takes") < statement.index(line)
    else:
        assert (
            statement.index("if (n > 0) then")
            < statement.index("host_takes")
            < statement.index("a(1) = 1")
            < statement.index("end if\nn = n + 1\n")
        )


def test_statements_that_share_lines_bring_the_fields_of_both_their_tables_up_to_date():
    from compiler.scopes.resident_splice import _on_shared_lines

    def statement(table, line):
        return {
            "source": "s.f90",
            "first_line": line,
            "last_line": line,
            "kind": "Assignment_Stmt",
            "arrays": [],
            "through": [
                {
                    "table": table,
                    "rank": 2,
                    "component": "points",
                    "field": "ustar",
                    "exists": "associated",
                }
            ],
        }

    (merged,) = _on_shared_lines([statement("faces", 4), statement("cells", 4)])
    assert sorted(item["table"] for item in merged["through"]) == [
        "cells",
        "faces",
    ]
