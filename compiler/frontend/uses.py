"""What a USE statement says: the module, and the names it brings into the scope."""

from __future__ import annotations

from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of

# The intrinsic modules of the IEEE procedures.
IEEE_MODULES = frozenset({"ieee_arithmetic", "ieee_exceptions"})
# The public names of the intrinsic IEEE modules (Fortran 2018, 17.10 and 17.11), which a USE of a module brings.
IEEE_NAMES = frozenset(
    {
        # ieee_exceptions
        "ieee_flag_type",
        "ieee_status_type",
        "ieee_modes_type",
        "ieee_overflow",
        "ieee_divide_by_zero",
        "ieee_invalid",
        "ieee_underflow",
        "ieee_inexact",
        "ieee_usual",
        "ieee_all",
        "ieee_get_flag",
        "ieee_get_halting_mode",
        "ieee_get_modes",
        "ieee_get_status",
        "ieee_set_flag",
        "ieee_set_halting_mode",
        "ieee_set_modes",
        "ieee_set_status",
        "ieee_support_flag",
        "ieee_support_halting",
        # ieee_arithmetic
        "ieee_class_type",
        "ieee_round_type",
        "ieee_signaling_nan",
        "ieee_quiet_nan",
        "ieee_negative_inf",
        "ieee_negative_normal",
        "ieee_negative_denormal",
        "ieee_negative_subnormal",
        "ieee_negative_zero",
        "ieee_positive_zero",
        "ieee_positive_subnormal",
        "ieee_positive_denormal",
        "ieee_positive_normal",
        "ieee_positive_inf",
        "ieee_other_value",
        "ieee_nearest",
        "ieee_to_zero",
        "ieee_up",
        "ieee_down",
        "ieee_away",
        "ieee_other",
        "ieee_class",
        "ieee_copy_sign",
        "ieee_fma",
        "ieee_get_rounding_mode",
        "ieee_get_underflow_mode",
        "ieee_int",
        "ieee_is_finite",
        "ieee_is_nan",
        "ieee_is_negative",
        "ieee_is_normal",
        "ieee_logb",
        "ieee_max",
        "ieee_max_mag",
        "ieee_max_num",
        "ieee_max_num_mag",
        "ieee_min",
        "ieee_min_mag",
        "ieee_min_num",
        "ieee_min_num_mag",
        "ieee_next_after",
        "ieee_next_down",
        "ieee_next_up",
        "ieee_quiet_eq",
        "ieee_quiet_ge",
        "ieee_quiet_gt",
        "ieee_quiet_le",
        "ieee_quiet_lt",
        "ieee_quiet_ne",
        "ieee_real",
        "ieee_rem",
        "ieee_rint",
        "ieee_scalb",
        "ieee_selected_real_kind",
        "ieee_set_rounding_mode",
        "ieee_set_underflow_mode",
        "ieee_signaling_eq",
        "ieee_signaling_ge",
        "ieee_signaling_gt",
        "ieee_signaling_le",
        "ieee_signaling_lt",
        "ieee_signaling_ne",
        "ieee_signbit",
        "ieee_support_datatype",
        "ieee_support_denormal",
        "ieee_support_subnormal",
        "ieee_support_divide",
        "ieee_support_inf",
        "ieee_support_io",
        "ieee_support_nan",
        "ieee_support_rounding",
        "ieee_support_sqrt",
        "ieee_support_standard",
        "ieee_support_underflow_control",
        "ieee_unordered",
        "ieee_value",
        # ieee_features
        "ieee_features_type",
        "ieee_datatype",
        "ieee_denormal",
        "ieee_divide",
        "ieee_halting",
        "ieee_inexact_flag",
        "ieee_inf",
        "ieee_invalid_flag",
        "ieee_nan",
        "ieee_rounding",
        "ieee_sqrt",
        "ieee_subnormal",
        "ieee_underflow_flag",
    }
)


@dataclass(frozen=True)
class UseItem:
    """One name of the list of a USE statement: the name in the scope and the name in the module, in lower case.

    An operator or an assignment is named as it is written, such as ``operator(+)``.
    """

    local: str
    remote: str
    # Whether the statement gives the name in the scope with ``local => remote``.
    renamed: bool


@dataclass(frozen=True)
class UseStatement:
    """A USE statement."""

    # ``intrinsic`` or ``non_intrinsic`` where the statement says which module it means, else empty.
    nature: str
    module: str
    # Whether the list is an ONLY list: no other name of the module comes into the scope.
    only: bool
    items: tuple[UseItem, ...]


def _item(node: Base) -> UseItem:
    if kind_of(node) == "Rename":
        return UseItem(
            str(node.items[1]).lower(), str(node.items[2]).lower(), True
        )
    return UseItem(str(node).lower(), str(node).lower(), False)


def use_statement(node: Base) -> UseStatement:
    """What a ``Use_Stmt`` says."""
    nature, _, module, only, names = node.items
    return UseStatement(
        "" if nature is None else str(nature).lower(),
        str(module).lower(),
        str(only).upper().replace(" ", "") == ",ONLY:",
        tuple(_item(name) for name in getattr(names, "items", ())),
    )
