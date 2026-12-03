"""Scalar lifetime and dependence analysis for checked execution plans."""

from .dependence import (
    Affine,
    affine_expression,
    ordered_conflicts,
    prove_region,
)
from .planning import build_execution_plan, format_plan, plan_function
from .proof import ParallelizationError

__all__ = [
    "Affine",
    "ParallelizationError",
    "affine_expression",
    "build_execution_plan",
    "format_plan",
    "ordered_conflicts",
    "plan_function",
    "prove_region",
]
