"""
What a USE statement says: the module, and the names it brings into the scope.
"""

from __future__ import annotations

from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of, read_generic_specs

# The intrinsic modules of the IEEE routines.
IEEE_MODULES = frozenset({"ieee_arithmetic", "ieee_exceptions"})

# The intrinsic modules that the standard defines, whose names it fixes.
INTRINSIC_MODULES = frozenset(
    {"iso_fortran_env", "iso_c_binding", *IEEE_MODULES, "ieee_features"}
)

# The module of the OpenMP library.
# It defines no operator, no assignment and no type with bindings.
# Its names begin with ``OPENMP_PREFIXES``.
OPENMP_MODULE = "omp_lib"
OPENMP_PREFIXES = ("omp_", "ompx_", "openmp_")


def is_intrinsic_module(module: str, nature: str) -> bool:
    """
    Tell whether a USE statement of ``module`` that no module of the sources
    answers means an intrinsic module that the standard defines.

    It does where it names one of ``INTRINSIC_MODULES`` and does not say
    NON_INTRINSIC; ``nature`` is that of ``UseStatement``.
    Such a module brings the names that the standard fixes, and the
    compiler's own (see ``may_bring_intrinsic_name``).
    None of them is a variable, and its functions and operators are pure.
    The functions of another, such as those of ``OPENMP_MODULE``, need not be.
    """
    return module in INTRINSIC_MODULES and nature != "non_intrinsic"


def may_bring_intrinsic_name(module: str, name: str) -> bool:
    """
    Tell whether one of ``INTRINSIC_MODULES`` may bring the lower-case
    ``name``.

    It may bring a name that the standard gives it, and one of the
    compiler's own, which begins as the standard's names of the module do:
    ``c_float128`` of ``iso_c_binding``, or ``ieee_`` names of the IEEE
    modules.
    ``iso_fortran_env`` brings the names of ``ISO_FORTRAN_ENV_NAMES``.
    """
    if module == "iso_fortran_env":
        return name in ISO_FORTRAN_ENV_NAMES
    if module == "iso_c_binding":
        return name.startswith("c_") or name == "f_c_string"
    return name.startswith("ieee_")


def may_mean_source(nature: str) -> bool:
    """
    Tell whether a USE statement of this nature may mean a module that a source
    holds.

    One that says INTRINSIC means none, whatever modules the sources hold;
    ``nature`` is that of ``UseStatement``.
    """
    return nature != "intrinsic"


# The public names of the intrinsic module ``iso_fortran_env`` (Fortran 2023,
# 16.10.2).
ISO_FORTRAN_ENV_NAMES = frozenset(
    {
        "atomic_int_kind",
        "atomic_logical_kind",
        "character_kinds",
        "character_storage_size",
        "compiler_options",
        "compiler_version",
        "current_team",
        "error_unit",
        "event_type",
        "file_storage_size",
        "initial_team",
        "input_unit",
        "int8",
        "int16",
        "int32",
        "int64",
        "integer_kinds",
        "iostat_end",
        "iostat_eor",
        "iostat_inquire_internal_unit",
        "lock_type",
        "logical8",
        "logical16",
        "logical32",
        "logical64",
        "logical_kinds",
        "notify_type",
        "numeric_storage_size",
        "output_unit",
        "parent_team",
        "real16",
        "real32",
        "real64",
        "real128",
        "real_kinds",
        "stat_failed_image",
        "stat_locked",
        "stat_locked_other_image",
        "stat_stopped_image",
        "stat_unlocked",
        "stat_unlocked_failed_image",
        "team_type",
    }
)

# The public names of the intrinsic IEEE modules (Fortran 2018, 17.10 and
# 17.11), which a USE of a module brings.
IEEE_EXCEPTIONS_NAMES = frozenset(
    {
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
    }
)
IEEE_ARITHMETIC_NAMES = frozenset(
    {
        *IEEE_EXCEPTIONS_NAMES,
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
    }
)
IEEE_FEATURES_NAMES = frozenset(
    {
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
IEEE_NAMES = IEEE_ARITHMETIC_NAMES | IEEE_FEATURES_NAMES


@dataclass(frozen=True)
class UseItem:
    """
    One name of the list of a USE statement: the name in the scope and the name
    in the module, in lower case.

    An operator or an assignment is named by its generic spec, such as
    ``operator(+)`` (see ``syntax.read_generic_specs``).
    """

    local: str
    remote: str

    # Whether the statement gives the name in the scope with
    # ``local => remote``.
    renamed: bool


@dataclass(frozen=True)
class UseStatement:
    """
    What a USE statement says, such as
    ``use, intrinsic :: iso_fortran_env, only: wp => real64``.
    """

    # ``intrinsic`` or ``non_intrinsic`` where the statement says which module
    # it means, else empty.
    nature: str

    module: str

    # Whether the list is an ONLY list: no other name of the module comes into
    # the scope.
    only: bool

    items: tuple[UseItem, ...]


def _read_use_item(node: Base) -> UseItem:
    if kind_of(node) == "Rename":
        # The first item is set for an operator: ``OPERATOR``.
        written = "{}" if node.items[0] is None else "operator({})"
        local, remote = (str(item).lower() for item in node.items[1:])
        return UseItem(written.format(local), written.format(remote), True)
    name = next(iter(read_generic_specs(str(node))), str(node).lower())
    return UseItem(name, name, False)


def read_use_statement(node: Base) -> UseStatement:
    """
    Read what a ``Use_Stmt`` says.

    For ``use flow, only: scale, wp => real64``:

        UseStatement(
            nature="",
            module="flow",
            only=True,
            items=(
                UseItem("scale", "scale", renamed=False),
                UseItem("wp", "real64", renamed=True),
            ),
        )
    """
    nature, _, module, only, names = node.items
    return UseStatement(
        "" if nature is None else str(nature).lower(),
        str(module).lower(),
        str(only).upper().replace(" ", "") == ",ONLY:",
        tuple(_read_use_item(name) for name in getattr(names, "items", ())),
    )
