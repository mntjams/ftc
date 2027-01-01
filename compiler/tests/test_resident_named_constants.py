"""
The rewrites give an array bound the value that a private array would have
there.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.frontend.syntax import list_children, parse_fortran
from compiler.ir import CompilationError
from compiler.scopes.numerical import evaluate_constant_bounds
from compiler.source_analysis.named_constants import collect_integer_constants
from compiler.source_analysis.routines import (
    find_entity_bounds,
    list_routines,
    list_type_declarations,
    read_entity_name,
)
from compiler.source_analysis.source_effects import SourceEffects


class Bounds(NamedTuple):
    """The lower and the upper bound of an array in each routine."""

    outer: tuple[int, int]
    inner: tuple[int, int]


# Bounds as written, with their values, or None where a private array may not
# have them.
# `half` is 2 in `base` and in `outer`, but 3 in `inner`.
# `swapped` gives it and `long` the name of each other.
BOUNDS = {
    "4": Bounds(outer=(1, 4), inner=(1, 4)),
    "half": Bounds(outer=(1, 2), inner=(1, 3)),
    "half - 1:2 * long": Bounds(outer=(1, 16), inner=(2, 16)),
    "-half:(half + 1) / 2": Bounds(outer=(-2, 1), inner=(-3, 2)),
    # A constant has the value of its expression where it is declared.
    "own": Bounds(outer=(1, 4), inner=(1, 4)),
    "inherited": Bounds(outer=(1, 8), inner=(1, 8)),
    # The parser keeps the kind of a literal as text.
    "kind(1.0d0)": Bounds(outer=(1, 8), inner=(1, 8)),
    "kind(1.0_dp)": Bounds(outer=(1, 8), inner=(1, 8)),
    "kind(1_long)": Bounds(outer=(1, 8), inner=(1, 8)),
    "4_long": Bounds(outer=(1, 4), inner=(1, 4)),
    "half**2": Bounds(outer=(1, 4), inner=(1, 9)),
    "max(half, 4)": None,
    "size(table)": None,
    "n": None,
    "half:n": None,
}

COUNTS = dedent("""\
    module base
    implicit none
    integer, parameter :: half = 2, long = 8, dp = kind(1.0d0)
    integer, parameter :: inherited = kind(1.0_dp)
    integer, parameter :: table(3) = 1
    end module
    module middle
    use base
    implicit none
    end module
    module swapped
    use base, only: half => long, long => half, dp, inherited, table
    implicit none
    end module
    module counts
    {in_module}
    implicit none
    contains
    subroutine outer(n)
    {in_routine}
    integer, intent(in) :: n
    integer, parameter :: own = 2 * half
    {arrays}
    contains
    subroutine inner
    integer, parameter :: half = 3
    {arrays}
    end subroutine
    end subroutine
    end module
    """)


def evaluate_shape(constants, scope, shape):
    """Evaluate the only axis of an array as the rewrites do."""
    (axis,) = list_children(shape)
    lower, upper = (
        1 if bound is None else constants.evaluate_bound(bound, scope)
        for bound in axis.items
    )
    return None if None in (lower, upper) else (lower, upper)


def evaluate_private(routine, name):
    """Evaluate the only axis of an array as for a private one."""
    try:
        (axis,) = evaluate_constant_bounds(
            routine, routine.scope.bindings[name]
        )
    except CompilationError:
        return None
    return axis


@pytest.mark.parametrize("place", ["in_module", "in_routine"])
@pytest.mark.parametrize(
    "uses",
    [
        "use base",
        "use middle",
        "use middle, only: half, long, dp, inherited, table",
        "use swapped, only: long => half, half => long, dp, inherited, table",
        "use, intrinsic :: iso_c_binding\nuse base",
    ],
)
def test_bounds_have_values_that_private_arrays_have(tmp_path, uses, place):
    names = {bound: f"w{number}" for number, bound in enumerate(BOUNDS)}
    arrays = "\n".join(
        f"real(8) :: {name}({bound})" for bound, name in names.items()
    )
    source = COUNTS.format_map(
        {"in_module": "", "in_routine": "", "arrays": arrays, place: uses}
    )
    path = tmp_path / "counts.f90"
    path.write_text(source)
    analysis = SourceEffects([path])
    constants = collect_integer_constants([source])

    routines = list_routines(parse_fortran(source))
    for field, scope in zip(Bounds._fields, routines, strict=True):
        expected = {
            bound: values and getattr(values, field)
            for bound, values in BOUNDS.items()
        }
        shapes = {
            read_entity_name(entity): find_entity_bounds(entity)
            for declaration in list_type_declarations(scope.node)
            for entity in declaration.entities
        }
        assert {
            bound: evaluate_shape(constants, scope, shapes[name])
            for bound, name in names.items()
        } == expected

        routine = analysis.routines[scope.qualified]
        assert {
            bound: evaluate_private(routine, name)
            for bound, name in names.items()
        } == expected
