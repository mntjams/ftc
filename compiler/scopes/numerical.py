"""
Public source-extraction packages for independently normalized routines.

Extraction owns normalization/capture/OpenMP facts. The compiler checks their
source identity, bindings and coordinate contract, then proves numerical
legality using its ordinary frontend. Original routine definition events stay in
clones.
"""

from __future__ import annotations

from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.lowering import SCALARIZED_ELEMENTS
from compiler.frontend.resolver import (
    UNKNOWN,
    Unknown,
    list_listed_names,
    list_whole_uses,
    read_scope_names,
)
from compiler.frontend.syntax import kind_of
from compiler.ir import CompilationError
from compiler.ir.integers import fits_integer, write_integer
from compiler.source_analysis.component_bindings import (
    ComponentAccess,
    find_component_access,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)

# The types an entry takes as arrays and scalar values: REAL of either kind and
# default INTEGER.
NUMERIC_TYPES = frozenset({("real", 4), ("real", 8), ("integer", 4)})

# The LOGICAL kinds that the variables of an entry's own may have.
LOGICAL_TYPES = frozenset({("logical", 1), ("logical", 4)})

# Default INTEGER and default LOGICAL, each as a type and its kind.
DEFAULT_INTEGER = ("integer", 4)
DEFAULT_LOGICAL = ("logical", 4)

# The attributes of an association that may not be there, or may change, while
# the entry nests run.
# Like ``syntax_queries.REACHABLE`` and ``LASTING``, they decide whether entry
# nests may take a variable for their own, or be given it.
UNCERTAIN = frozenset({"optional", "asynchronous"})

# The inquiries about an array that an entry answers from the bounds and extents
# it is given.
ARRAY_INQUIRIES = frozenset({"lbound", "ubound", "size"})

# The INTEGER kind in which the conditions of an entry's call compare bounds and
# extents.
GUARD_KIND = "c_int64_t"

# What is raised for a private array whose bounds are not constants.
_CONSTANT_BOUNDS = "inline private arrays require constant explicit bounds"


@dataclass(frozen=True)
class DummyArgument:
    """
    A dummy argument of an entry: an array, the lower bound of one dimension
    of an array, or a scalar.
    """

    name: str

    # The root of the variable that the caller passes, such as ``argument::u``
    # for a dummy argument ``u`` of the calling routine.
    # For a lower bound, the root of the array.
    resource: str

    # 0 for a scalar and for a lower bound.
    rank: int

    # The dimension of the array, counted from 1, whose lower bound this is.
    # None for an array and for a scalar.
    lower_bound_dimension: int | None = None


def find_known_access(
    analysis: SourceEffects, scope: Scope, node: Base
) -> ComponentAccess | Unknown | None:
    """
    Find what a component reference accesses.

    Returns None for any other node, and UNKNOWN for a reference that cannot be
    followed.
    """
    try:
        return find_component_access(analysis, scope, node)
    except CompilationError:
        return UNKNOWN


def resolve_resource_binding(
    analysis: SourceEffects, routine: Routine, resource: str
) -> Binding:
    """
    Find the binding by which a routine sees a variable or a constant.

    The routine may see it under whatever name a USE gives it. The resource is
    neither a component nor a dummy argument: those a routine sees under their
    own names. Raises where the routine sees the resource under no name.
    """
    candidates = {resource.rsplit("::", 1)[-1]}
    current: Scope | None = routine.scope
    while current:
        imports = read_scope_names(current.node).imports
        candidates.update(current.bindings)
        candidates.update(list_listed_names(imports))
        for module in list_whole_uses(imports):
            candidates.update(analysis.resolver.list_offered(module))
        current = current.parent

    for name in sorted(candidates):
        binding = analysis.find_variable(routine.scope, name)
        if isinstance(binding, Binding) and binding.root == resource:
            return binding

    raise CompilationError(
        "numerical source resource is unavailable in original routine: "
        + resource
    )


def evaluate_constant_bounds(
    routine: Routine, binding: Binding
) -> tuple[tuple[int, int], ...]:
    """
    Evaluate the constant bounds of a private array, ``(lower, upper)`` per
    axis.

    For ``real :: w(0:2, 3)`` they are ``((0, 2), (1, 3))``. Raises where a
    bound is not a constant, and where the array has more elements than the
    budget ``SCALARIZED_ELEMENTS`` allows.
    """
    if not binding.rank or len(binding.shape_nodes) != binding.rank:
        raise CompilationError(_CONSTANT_BOUNDS)

    result: list[tuple[int, int]] = []
    elements = 1
    scope = binding.declaring_scope or routine.scope
    for axis in binding.shape_nodes:
        if kind_of(axis) != "Explicit_Shape_Spec" or axis.items[1] is None:
            raise CompilationError(_CONSTANT_BOUNDS)

        try:
            lower = (
                scope.evaluate_constant(axis.items[0])
                if axis.items[0] is not None
                else 1
            )
            upper = scope.evaluate_constant(axis.items[1])
        except CompilationError as error:
            raise CompilationError(_CONSTANT_BOUNDS) from error

        if not fits_integer(lower) or not fits_integer(upper):
            raise CompilationError(
                "inline private array bounds exceed the INTEGER ABI"
            )

        elements *= max(0, upper - lower + 1)
        result.append((lower, upper))

    if elements > SCALARIZED_ELEMENTS:
        raise CompilationError(
            "inline private array exceeds the bounded element budget"
        )
    return tuple(result)


def write_constant_shape(routine: Routine, binding: Binding) -> tuple[str, ...]:
    """
    Write the shape of a private array as a declaration writes it.

    For ``real :: w(0:2, 3)`` it is ``("0:2", "1:3")``. Raises where
    ``evaluate_constant_bounds`` does.
    """
    return tuple(
        f"{write_integer(lower)}:{write_integer(upper)}"
        for lower, upper in evaluate_constant_bounds(routine, binding)
    )
