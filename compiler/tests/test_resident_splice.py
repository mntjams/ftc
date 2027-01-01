"""Compiled resident entries are called from the source spans they replace."""

import json
import subprocess
from hashlib import sha256
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.storage import make_arrays_addressable
from compiler.scopes.resident_splice import splice_resident_entries
from compiler.tests.resident_application_support import (
    prepare_sources,
    require_fortran,
)

SOURCE = dedent("""\
    subroutine update(u, mask, n)
      u=1
      mask=0
      n=n+1
    end subroutine
    """)


def make_package(tmp_path, *, rejected=()):
    """
    Write `SOURCE` and make a package, as `compile_resident_entries` records
    it, of one entry that replaces line 2, `u=1`, and of the spans `rejected`.

    Return the path of the source and the package.
    """
    source = tmp_path / "example.f90"
    source.write_text(SOURCE)
    entry_nests = {
        "source": str(source),
        "first_line": 2,
        "last_line": 2,
        "routine": "example::update",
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
        "entries": [{"entry_nests": entry_nests, "entry": entry}],
        "rejected": list(rejected),
    }


def test_compiled_span_becomes_guarded_entry_call_with_original_as_fallback(
    tmp_path,
):
    source, compiled = make_package(tmp_path)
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

    # Where the nest is not of the shape the entry was compiled for, the
    # original statement runs.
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

    # Arrays pass as handles, lower bounds as inquiries and scalars by name, in
    # the entry's order.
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

    # The original statement runs where the domain is not active, and where an
    # array could not be kept as it is bound here.
    # With no record of what it does as host code, every value comes back first.
    active = lines.index("      fort_resident = resident%active")
    assert lines[lines.index("      else", active) + 1 :][:2] == [
        "        if (resident%active) call resident%publish()",
        "  u=1",
    ]


def test_where_device_does_not_run_entry_its_statements_get_what_they_need_as_host_code(
    tmp_path,
):
    source, compiled = make_package(tmp_path)
    entry_nests = compiled["entries"][0]["entry_nests"]
    entry_nests["fallback"] = {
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

    # Where entries run in what the statements call, the stay ends; where what
    # they reach is not known, every value comes back.
    for judged, action in (
        ({**entry_nests["fallback"], "leave": True}, "end_epoch"),
        ({**entry_nests["fallback"], "publish": True}, "publish"),
    ):
        entry_nests["fallback"] = judged
        splice_resident_entries([compiled], tmp_path / action)
        text = (tmp_path / action / "example.f90").read_text()
        assert (
            f"""\
      else
        if (resident%active) call resident%{action}()
  u=1
"""
            in text
        )


def test_rejected_span_publishes_first_unless_caller_supplies_its_text(
    tmp_path,
):
    source = str(tmp_path / "example.f90")
    rejected = [
        {
            "routine": "example::update",
            "source": source,
            "first_line": line,
            "last_line": line,
            "reason": "unsupported",
            "arrays": [],
            "publish": True,
        }
        for line in (3, 4)
    ]
    _source, compiled = make_package(tmp_path, rejected=rejected)
    seen = []

    def write_replacement(region, original):
        seen.append((region["first_line"], original))
        return (
            "  ! kept by the caller\n" + original
            if region["first_line"] == 4
            else None
        )

    result = splice_resident_entries(
        [compiled], tmp_path / "generated", native=write_replacement
    )
    assert result["sources"][0]["region_count"] == 3
    assert sorted(seen) == [(3, "  mask=0\n"), (4, "  n=n+1\n")]
    generated = (tmp_path / "generated/example.f90").read_text()
    assert (
        """\
    block
      use fort_resident_application, only: resident
      if (resident%active) call resident%publish()
    end block
  mask=0
"""
    ) in generated
    assert (
        dedent("""\
              ! kept by the caller
              n=n+1
            end subroutine
            """)
        in generated
    )
    assert generated.count("publish()") == 2


def test_changed_sources_overlaps_and_unknown_array_types_are_refused(tmp_path):
    source, compiled = make_package(tmp_path)
    overlapping = {
        **compiled,
        "rejected": [
            {
                "routine": "example::update",
                "source": str(source),
                "first_line": 2,
                "last_line": 3,
                "reason": "unsupported",
                "arrays": [],
                "publish": True,
            }
        ],
    }
    with pytest.raises(ValueError, match="Overlapping"):
        splice_resident_entries([overlapping], tmp_path / "overlap")

    compiled["entries"][0]["entry_nests"]["resources"][0]["kind"] = 16
    with pytest.raises(ValueError, match="Unsupported resident array ABI"):
        splice_resident_entries([compiled], tmp_path / "abi")
    compiled["entries"][0]["entry_nests"]["resources"][0]["kind"] = 8

    # Two sources of one name, from two directories: neither is written in the
    # other's place.
    (tmp_path / "other").mkdir()
    _other, elsewhere = make_package(tmp_path / "other")
    with pytest.raises(ValueError, match="share the name example.f90"):
        splice_resident_entries([compiled, elsewhere], tmp_path / "named")

    source.write_text(SOURCE + "! edited\n")
    with pytest.raises(ValueError, match="source changed"):
        splice_resident_entries([compiled], tmp_path / "changed")


def test_bindable_arrays_get_target_and_everything_else_is_left_alone():
    text = dedent("""\
        module fields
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
        """)
    changed = make_arrays_addressable(text)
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
    assert make_arrays_addressable(changed) == changed


INTERFACES = dedent("""\
    module solver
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
    """)

CONFORMING = dedent("""\
    module walls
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
    """)


def check_syntax(directory, texts):
    """Check that GNU Fortran accepts named source texts, in order."""
    fortran = require_fortran()
    for name, text in texts.items():
        (directory / name).write_text(text)
        result = subprocess.run(
            [fortran, "-fcray-pointer", "-fsyntax-only", name],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def check_changed(directory, changed):
    """Check that a changed text compiles and that a new pass leaves it."""
    assert make_arrays_addressable(changed) == changed
    check_syntax(directory, {"m.f90": changed})


def test_dummy_array_gets_target_from_its_declaration_in_whichever_source(
    tmp_path,
):
    # The source whose arrays are bound declares the interfaces; another holds
    # the routines that conform.
    solver, walls = (
        make_arrays_addressable(INTERFACES),
        make_arrays_addressable(CONFORMING, own=False),
    )
    assert solver.count("REAL(KIND = 8), INTENT(INOUT), TARGET :: a(:)") == 3
    assert "REAL(KIND = 8), ALLOCATABLE, TARGET :: residual(:)" in solver

    # The interface body of a C routine follows the same rule.
    assert "REAL(KIND = 8), INTENT(INOUT), TARGET :: a(n)\n" in solver

    assert walls.count("REAL(KIND = 8), INTENT(INOUT), TARGET :: a(:)") == 3
    assert "  real(8), allocatable :: heights(:)\n" in walls

    check_syntax(tmp_path, {"solver.f90": solver, "walls.f90": walls})


def write_declaring_module(declarations="", dummies="integer :: p, q, n"):
    """Write a module and a routine whose dummy arguments are p, q and n."""
    return dedent("""\
        module m
        implicit none
        {declarations}
        contains
        subroutine show(p, q, n)
        {dummies}
        end subroutine
        end module
        """).format(declarations=declarations, dummies=dummies)


# Modules whose separate statements leave no variable that may get TARGET.
WITHOUT_TARGET = {
    "dummy pointer": write_declaring_module(
        dummies="integer, intent(in) :: p(:), q, n\npointer :: p"
    ),
    "dummy target": write_declaring_module(
        dummies="integer, intent(in) :: p(:), q, n\ntarget :: p"
    ),
    "module pointer": write_declaring_module("integer :: w(:)\npointer :: w"),
    "module target": write_declaring_module("integer :: w(3)\ntarget :: w"),
    "named constant": write_declaring_module(
        "integer :: w(3)\nparameter (w = [1, 2, 3])"
    ),
    "EQUIVALENCE": write_declaring_module(
        "integer :: w(3), v\nequivalence (v, w(1))"
    ),
    "Cray pointee": write_declaring_module(
        "integer :: w(3)\npointer (address, w)"
    ),
}


@pytest.mark.parametrize("text", WITHOUT_TARGET.values(), ids=WITHOUT_TARGET)
def test_separate_statement_can_rule_target_out(tmp_path, text):
    assert make_arrays_addressable(text) == text
    check_syntax(tmp_path, {"m.f90": text})


def test_only_variables_that_need_target_gain_it_in_each_scope(tmp_path):
    text = dedent("""\
        module m
        implicit none
        integer :: w(3), size_w = size(w), v
        dimension :: v(2)
        contains
        subroutine show(p, q, n)
        integer, intent(in) :: p(:), q(:), n
        pointer :: p
        end subroutine
        subroutine count(p)
        integer, intent(in) :: p(:)
        block
        integer :: p
        pointer :: p(:)
        nullify(p)
        end block
        end subroutine
        end module
        """)
    changed = make_arrays_addressable(text)
    assert changed == dedent("""\
        module m
        implicit none
        INTEGER, TARGET :: w(3)
        INTEGER :: size_w = SIZE(w)
        INTEGER, TARGET :: v
        dimension :: v(2)
        contains
        subroutine show(p, q, n)
        INTEGER, INTENT(IN) :: p(:)
        INTEGER, INTENT(IN), TARGET :: q(:)
        INTEGER, INTENT(IN) :: n
        pointer :: p
        end subroutine
        subroutine count(p)
        INTEGER, INTENT(IN), TARGET :: p(:)
        block
        integer :: p
        pointer :: p(:)
        nullify(p)
        end block
        end subroutine
        end module
        """)
    check_changed(tmp_path, changed)


def test_allocatable_dummy_gets_target_beside_local_of_unbound_source(
    tmp_path,
):
    text = write_declaring_module(
        dummies="integer, allocatable :: p(:), local(:)\ninteger :: q, n"
    )
    changed = make_arrays_addressable(text, own=False)
    assert changed == text.replace(
        "integer, allocatable :: p(:), local(:)\n",
        "INTEGER, ALLOCATABLE, TARGET :: p(:)\n"
        "INTEGER, ALLOCATABLE :: local(:)\n",
    )
    assert make_arrays_addressable(changed, own=False) == changed
    check_syntax(tmp_path, {"m.f90": changed})


def write_callback_module(interface, dummies, *, binding="", passed="work"):
    """
    Write a module that passes the routine ``passed`` for a dummy routine.

    ``interface`` holds the interface ``work_i`` of the dummy routine.
    ``dummies`` declares the arguments ``a`` and ``n`` of the module's own
    routine, ``work``.
    """
    return dedent("""\
        module m
        implicit none
        {interface}
        contains
        subroutine apply(callback)
        procedure(work_i) :: callback
        end subroutine
        subroutine work(a, n){binding}
        {dummies}
        end subroutine
        subroutine run()
        call apply({passed})
        end subroutine
        end module
        """).format(
        interface=interface, dummies=dummies, binding=binding, passed=passed
    )


def write_interface(name, dummies, *, binding="", opening="interface"):
    """Write an interface block for one routine with arguments a and n."""
    return dedent("""\
        {opening}
        subroutine {name}(a, n){binding}
        {dummies}
        end subroutine
        end interface""").format(
        opening=opening, name=name, binding=binding, dummies=dummies
    )


# Declarations of the same dummy arguments ``a``, an array, and ``n``, a scalar.
INTENT_FORMS = {
    "inline": "integer, intent(in) :: a(:)\ninteger, intent(in) :: n",
    "grouped with scalar": "integer, intent(in) :: n, a(:)",
    "INTENT statement": "integer :: a(:), n\nintent(in) :: a, n",
    "DIMENSION statement": "integer, intent(in) :: a, n\ndimension :: a(:)",
    "statements before type": ("intent(in) a, n\ndimension a(:)\ninteger a, n"),
}
ALLOCATABLE_FORMS = {
    "inline": "integer, allocatable :: a(:)\ninteger :: n",
    "grouped with scalar": "integer, allocatable :: a(:), s\ninteger :: n",
    "ALLOCATABLE statement": "integer :: a(:), n\nallocatable :: a",
    "ALLOCATABLE statement with shape": (
        "integer :: a, n\nallocatable :: a(:)"
    ),
}


@pytest.mark.parametrize("swapped", [False, True], ids=["routine", "interface"])
@pytest.mark.parametrize(
    ("inline", "form"),
    [
        pytest.param(forms["inline"], form, id=f"{attribute}-{name}")
        for attribute, forms in (
            ("INTENT", INTENT_FORMS),
            ("ALLOCATABLE", ALLOCATABLE_FORMS),
        )
        for name, form in forms.items()
    ],
)
def test_callback_agrees_with_interface_that_declares_it_differently(
    tmp_path, inline, form, swapped
):
    described, defined = (form, inline) if swapped else (inline, form)
    text = write_callback_module(
        write_interface("work_i", described, opening="abstract interface"),
        defined,
    )
    changed = make_arrays_addressable(text)

    targets = [line for line in changed.splitlines() if "TARGET" in line]
    names = [line.split(" :: ")[1].removesuffix("(:)") for line in targets]
    assert names == ["a", "a"]
    check_changed(tmp_path, changed)


# Sources whose interface bodies must agree with another declaration of ``a``.
DESCRIBED_ROUTINES = {
    "callback": write_callback_module(
        write_interface("work_i", INTENT_FORMS["inline"]),
        INTENT_FORMS["inline"],
    ),
    "BIND(C) callback": write_callback_module(
        write_interface("work_i", INTENT_FORMS["inline"], binding=" bind(C)"),
        INTENT_FORMS["inline"],
        binding=" bind(C)",
    ),
    "external routine as callback": write_callback_module(
        write_interface(
            "work_i", INTENT_FORMS["inline"], opening="abstract interface"
        )
        + "\n"
        + write_interface("outside", INTENT_FORMS["inline"]),
        INTENT_FORMS["inline"],
        passed="outside",
    ),
}


@pytest.mark.parametrize(
    "text", DESCRIBED_ROUTINES.values(), ids=DESCRIBED_ROUTINES
)
def test_interface_body_agrees_with_routine_it_describes(tmp_path, text):
    changed = make_arrays_addressable(text)
    assert changed == text.replace(
        "integer, intent(in) :: a(:)", "INTEGER, INTENT(IN), TARGET :: a(:)"
    )
    check_changed(tmp_path, changed)


class SameTypes(NamedTuple):
    """
    Declarations that give ``a`` and ``n`` the same types in an interface and
    in the routine passed, and how many get TARGET.
    """

    described: str
    defined: str
    targets: int = 2


SAME_TYPES = {
    "DOUBLE PRECISION": SameTypes(
        "real(8), intent(in) :: a(:)\ninteger, intent(in) :: n",
        "double precision, intent(in) :: a(:)\ninteger, intent(in) :: n",
    ),
    "DOUBLE PRECISION in one word": SameTypes(
        "doubleprecision, intent(in) :: a(:)\ninteger, intent(in) :: n",
        "real(8), intent(in) :: a(:)\ninteger, intent(in) :: n",
    ),
    "BYTE": SameTypes(
        "byte, intent(in) :: a(:)\ninteger, intent(in) :: n",
        "integer(1), intent(in) :: a(:)\ninteger, intent(in) :: n",
    ),
    # An interface body does not take IMPLICIT NONE from its module.
    "default implicit types": SameTypes(
        "dimension a(:)\nintent(in) a, n",
        "real, intent(in) :: a(:)\ninteger, intent(in) :: n",
    ),
    "IMPLICIT statement": SameTypes(
        "real(8), intent(in) :: a(:)\ninteger, intent(in) :: n",
        "implicit double precision (a-c, x), integer (n)\n"
        "intent(in) a, n\ndimension a(:)",
    ),
    "implicit type without TARGET": SameTypes(
        "complex, intent(in) :: a(:)\ninteger, intent(in) :: n",
        "implicit complex (a), integer (n)\ndimension a(:)\nintent(in) a, n",
        targets=0,
    ),
}


@pytest.mark.parametrize("types", SAME_TYPES.values(), ids=SAME_TYPES)
def test_callback_agrees_with_interface_that_gives_types_differently(
    tmp_path, types
):
    text = write_callback_module(
        write_interface("work_i", types.described), types.defined
    )
    changed = make_arrays_addressable(text)
    assert changed.count("TARGET") == types.targets
    check_changed(tmp_path, changed)


@pytest.mark.parametrize(
    "function",
    [
        "function g(a)\nreal, allocatable :: g(:)",
        "function g(a)\ndouble precision g\nallocatable g(:)",
        "function g(a)\nallocatable g(:)",
        "real(8) function g(a)\nallocatable g(:)",
        "function g(a) result(r)\nreal, allocatable :: r(:)",
    ],
    ids=["inline", "statement", "implicit type", "type in header", "RESULT"],
)
def test_result_in_interface_body_is_left_alone(tmp_path, function):
    text = dedent("""\
        module m
        interface
        {function}
        integer, intent(in) :: a(:)
        end function
        end interface
        end module
        """).format(function=function)
    changed = make_arrays_addressable(text)
    assert changed == text.replace(
        "integer, intent(in) :: a(:)", "INTEGER, INTENT(IN), TARGET :: a(:)"
    )
    check_syntax(tmp_path, {"m.f90": changed})


# Declarations of ``a`` and ``n`` around the statement function ``twice``.
AROUND_STATEMENT_FUNCTION = {
    "array before": dedent("""\
        integer, intent(in) :: a(:)
        real twice, z
        twice(z) = 2 * z
        integer, intent(in) :: n"""),
    "array after": dedent("""\
        integer, intent(in) :: n
        real twice, z
        twice(z) = 2 * z
        integer, intent(in) :: a(:)"""),
    "attributes after": dedent("""\
        integer :: a, n
        real twice, z
        twice(z) = 2 * z
        intent(in) a, n
        dimension a(:)"""),
}


@pytest.mark.parametrize(
    "dummies",
    AROUND_STATEMENT_FUNCTION.values(),
    ids=AROUND_STATEMENT_FUNCTION,
)
def test_declarations_around_statement_function_are_read(tmp_path, dummies):
    text = write_callback_module(
        write_interface("work_i", INTENT_FORMS["inline"]), dummies
    )
    changed = make_arrays_addressable(text)
    assert changed.count("TARGET") == 2
    check_changed(tmp_path, changed)


def test_implicitly_typed_arrays_around_statement_function_get_target(
    tmp_path,
):
    text = dedent("""\
        module m
        contains
        subroutine show(y, v, p)
        dimension y(3)
        intent(in) y
        twice(z) = 2 * z
        dimension v(3), p(:)
        intent(in) v
        pointer p
        end subroutine
        end module
        """)
    changed = make_arrays_addressable(text)
    assert changed == text.replace(
        "dimension y(3)", "TARGET :: y\ndimension y(3)"
    ).replace("dimension v(3)", "TARGET :: v\ndimension v(3)")
    check_changed(tmp_path, changed)


@pytest.mark.parametrize(
    "form",
    [
        "integer, intent(in) :: {arrays}",
        "dimension {arrays}\nintent(in) {listed}",
    ],
    ids=["type declaration", "implicit type"],
)
def test_written_declaration_fits_line_length_limit(tmp_path, form):
    names = [f"argument_with_long_name_{number}" for number in range(8)]
    listed = ", &\n".join(names)
    arrays = ", &\n".join(f"{name}(3)" for name in names)
    declared = form.format(arrays=arrays, listed=listed)
    text = dedent("""\
        module m
        contains
        subroutine show({listed})
        {declared}
        end subroutine
        end module
        """).format(listed=listed, declared=declared)
    changed = make_arrays_addressable(text)
    assert changed.count("TARGET") == 1
    assert max(map(len, changed.splitlines())) <= 132
    check_changed(tmp_path, changed)


def test_routine_before_unnamed_main_program_agrees_with_its_interface(
    tmp_path,
):
    text = dedent("""\
        module m
        contains
        subroutine work(a, n)
        integer, intent(in) :: n, a(:)
        end subroutine
        end module
        use m
        {interface}
        procedure(work_i), pointer :: callback
        callback => work
        end
        """).format(interface=write_interface("work_i", INTENT_FORMS["inline"]))
    changed = make_arrays_addressable(text)
    assert changed.count("TARGET :: a(:)") == 2
    check_changed(tmp_path, changed)


def test_allocatable_result_typed_by_its_header_gets_target(tmp_path):
    text = write_declaring_module().replace(
        "end module",
        dedent("""\
            integer function count_all() result(c)
            allocatable :: c(:)
            allocate(c(3))
            end function
            end module"""),
    )
    changed = make_arrays_addressable(text)
    assert changed == text.replace(
        "allocatable :: c(:)", "TARGET :: c\nallocatable :: c(:)"
    )
    check_syntax(tmp_path, {"m.f90": changed})


def test_implicit_type_comes_from_nearest_scope(tmp_path):
    text = dedent("""\
        module m
        implicit complex (c), logical (l)
        dimension c(2), l(2), x(2)
        contains
        subroutine show(c, x)
        implicit integer (c)
        intent(in) c, x
        dimension c(:), x(:)
        contains
        subroutine inner(c, l)
        intent(in) c, l
        dimension c(:), l(:)
        end subroutine
        end subroutine
        end module
        """)
    changed = make_arrays_addressable(text)
    assert changed == dedent("""\
        module m
        implicit complex (c), logical (l)
        TARGET :: l, x
        dimension c(2), l(2), x(2)
        contains
        subroutine show(c, x)
        implicit integer (c)
        TARGET :: c, x
        intent(in) c, x
        dimension c(:), x(:)
        contains
        subroutine inner(c, l)
        TARGET :: c, l
        intent(in) c, l
        dimension c(:), l(:)
        end subroutine
        end subroutine
        end module
        """)
    check_changed(tmp_path, changed)


def test_only_allocatable_dummy_of_external_definition_gets_target():
    text = dedent("""\
        subroutine outside(a, w)
        integer, intent(in) :: a(3)
        integer, allocatable :: w(:)
        end subroutine
        """)
    assert make_arrays_addressable(text) == text.replace(
        "integer, allocatable :: w(:)", "INTEGER, ALLOCATABLE, TARGET :: w(:)"
    )


def test_one_line_if_guards_action_access(tmp_path):
    # A statement that shared its line stands on a line of its own once the
    # source is prepared, and is no part of the IF.

    text = dedent("""\
            module m
            implicit none
            contains
            subroutine s(a, n)
            integer :: n, i
            real :: a(10)
            do i = 1, 10
              a(i) = a(i) + 1
            end do
            if (n > 0) a(1) = 1; n = n + 1
            end subroutine
            end module
            """)
    _, prepared_texts = prepare_sources(tmp_path, {"m.f90": text}, ("m::s",))
    text = prepared_texts["m.f90"]

    assert "host_modify" not in text
    statement = text[text.rindex("end do\n") :]
    assert (
        statement.index("if (n > 0) then")
        < statement.index("host_takes")
        < statement.index("a(1) = 1")
        < statement.index("end if", statement.index("a(1) = 1"))
    )
    assert "end if\nn = n + 1" in statement


def test_statements_that_share_lines_bring_fields_of_both_their_tables_up_to_date():
    from compiler.scopes.resident_splice import _merge_on_shared_lines

    def make_statement(table, line):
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

    (merged,) = _merge_on_shared_lines(
        [make_statement("faces", 4), make_statement("cells", 4)]
    )
    assert sorted(item["table"] for item in merged["through"]) == [
        "cells",
        "faces",
    ]
