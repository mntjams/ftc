"""Rewrite a loop form written for a CPU cache into one whose points are independent.

The rewrite keeps every arithmetic expression and its evaluation order. It
changes only where intermediate values live, so that each output point can be
computed on its own.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import item_span, parse_fortran

from .anchors import _split_top_level_args


class InlinedScratch(TypedDict):
    """A procedure whose tile scratch arrays were inlined into their consumer."""

    routine: str
    scratch_arrays: list[str]


def _do_loop_info(loop_node: Base) -> tuple[str, list[Base]]:
    header = next(
        (
            item
            for item in loop_node.content
            if type(item).__name__ == "Nonlabel_Do_Stmt"
        ),
        None,
    )
    if header is None or len(header.items) < 2 or header.items[1] is None:
        raise ValueError("Expected counted DO construct")
    counted = header.items[1].items[1]
    if not counted:
        raise ValueError("Expected counted DO loop control")
    var = str(counted[0]).lower()
    bounds = list(counted[1])
    return var, bounds


def _loop_statements(node: Base) -> list[Base]:
    return [
        item
        for item in node.content
        if type(item).__name__
        not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}
    ]


def _extract_consumer_upper_bound(
    bound_expr: str, outer_var: str, outer_hi: str
) -> str:
    text = re.sub(r"\s+", "", bound_expr)
    m = re.fullmatch(r"min\((.+)\)", text, re.IGNORECASE)
    if m:
        args = _split_top_level_args(m.group(1))
        for arg in args:
            if not re.search(
                rf"\b{re.escape(outer_var)}\b", arg, re.IGNORECASE
            ):
                return arg
    if not re.search(rf"\b{re.escape(outer_var)}\b", text, re.IGNORECASE):
        return bound_expr.strip()
    return outer_hi.strip()


def _parse_local_index_assignment(
    lhs_str: str, rhs_str: str, inner_vars: set[str], outer_vars: set[str]
) -> tuple[str, str, str, int] | None:
    """Match ``lvar = inner_var - outer_var (+ int)?``."""
    if "(" in lhs_str:
        return None
    clean_rhs = re.sub(r"\s+", "", rhs_str).lower()
    for ivar in inner_vars:
        for ovar in outer_vars:
            m = re.fullmatch(
                rf"{re.escape(ivar)}-{re.escape(ovar)}([+-]\d+)?",
                clean_rhs,
            )
            if m:
                offset = int(m.group(1)) if m.group(1) else 0
                return lhs_str.strip().lower(), ivar, ovar, offset
    return None


def _shift_vars(
    expression: str,
    var_map: dict[str, str],
    offsets: Sequence[int],
    ordered_axes: Sequence[str],
) -> str:
    """Shift loop variables in ``expression`` in a single pass."""
    mapping: dict[str, str] = {}
    for axis_idx, pvar in enumerate(ordered_axes):
        cvar = var_map[pvar]
        off = offsets[axis_idx]
        mapping[pvar] = f"({cvar}+({off}))" if off != 0 else cvar
    if not mapping:
        return expression
    pattern = re.compile(
        r"(?<![.%_])\b(" + "|".join(re.escape(v) for v in mapping) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: mapping[m.group(1).lower()], expression)


def _unpack_3d_nest(
    nest_node: Base,
) -> tuple[str, list[Base], str, list[Base], str, list[Base], list[Base]]:
    """Unpack a 3-level loop nest, allowing hoisted assignments between loop headers."""
    v2, b2 = _do_loop_info(nest_node)
    stmts2 = _loop_statements(nest_node)
    assigns2 = [s for s in stmts2 if type(s).__name__ == "Assignment_Stmt"]
    loops2 = [
        s for s in stmts2 if type(s).__name__ == "Block_Nonlabel_Do_Construct"
    ]
    if len(loops2) != 1 or len(assigns2) + 1 != len(stmts2):
        raise ValueError("Expected single nested loop at level 2")
    v1, b1 = _do_loop_info(loops2[0])
    stmts1 = _loop_statements(loops2[0])
    assigns1 = [s for s in stmts1 if type(s).__name__ == "Assignment_Stmt"]
    loops1 = [
        s for s in stmts1 if type(s).__name__ == "Block_Nonlabel_Do_Construct"
    ]
    if len(loops1) != 1 or len(assigns1) + 1 != len(stmts1):
        raise ValueError("Expected single nested loop at level 1")
    v0, b0 = _do_loop_info(loops1[0])
    return (
        v2,
        b2,
        v1,
        b1,
        v0,
        b0,
        assigns2 + assigns1 + _loop_statements(loops1[0]),
    )


def inline_tile_scratch_nests(
    source_text: str,
) -> tuple[str, list[InlinedScratch]]:
    """Inline 3D producer-consumer private tile scratch arrays into pointwise loops."""
    lines = source_text.splitlines(keepends=True)
    tree = parse_fortran(source_text)
    changes: list[tuple[int, int, str, InlinedScratch]] = []

    for routine in (
        n for n in walk(tree) if type(n).__name__ == "Subroutine_Subprogram"
    ):
        header = next(
            n for n in routine.content if type(n).__name__ == "Subroutine_Stmt"
        )
        rname = str(header.items[1]).lower()
        execution = next(
            (
                n
                for n in routine.content
                if type(n).__name__ == "Execution_Part"
            ),
            None,
        )
        if execution is None:
            continue
        tiles = [
            n
            for n in execution.content
            if type(n).__name__ == "Block_Nonlabel_Do_Construct"
        ]
        for tile in tiles:
            # Verify 3-level outer tile nest containing [producer, consumer]
            try:
                o_var2, o_b2 = _do_loop_info(tile)
                c2 = _loop_statements(tile)
                if (
                    len(c2) != 1
                    or type(c2[0]).__name__ != "Block_Nonlabel_Do_Construct"
                ):
                    continue
                mid = c2[0]
                o_var1, o_b1 = _do_loop_info(mid)
                c1 = _loop_statements(mid)
                if (
                    len(c1) != 1
                    or type(c1[0]).__name__ != "Block_Nonlabel_Do_Construct"
                ):
                    continue
                inner = c1[0]
                o_var0, o_b0 = _do_loop_info(inner)
                pair = _loop_statements(inner)
                if len(pair) != 2 or any(
                    type(n).__name__ != "Block_Nonlabel_Do_Construct"
                    for n in pair
                ):
                    continue
                producer, consumer = pair
                # Unpack 3-level producer and consumer nests
                p_var2, _, p_var1, _, p_var0, _, prod_stmts = _unpack_3d_nest(
                    producer
                )
                c_var2, c_b2, c_var1, c_b1, c_var0, c_b0, cons_stmts = (
                    _unpack_3d_nest(consumer)
                )
            except ValueError:
                continue

            outer_vars = {o_var0, o_var1, o_var2}
            prod_vars = {p_var0, p_var1, p_var2}
            cons_vars = {c_var0, c_var1, c_var2}

            prod_local_idx: dict[
                str, tuple[str, int]
            ] = {}  # lvar -> (p_loop_var, const_offset)
            scalar_defs: dict[str, str] = {}
            scratch_defs: dict[tuple[str, tuple[str, str, str]], str] = {}
            straight_line = True
            for stmt in prod_stmts:
                if type(stmt).__name__ != "Assignment_Stmt":
                    straight_line = False
                    break
                lhs, _, rhs = stmt.items
                lhs_str = str(lhs).strip()
                parsed_idx = _parse_local_index_assignment(
                    lhs_str, str(rhs), prod_vars, outer_vars
                )
                if parsed_idx is not None:
                    lvar, ivar, _ovar, off = parsed_idx
                    prod_local_idx[lvar] = (ivar, off)
                    continue
                expr = str(rhs)
                if scalar_defs:
                    pat = re.compile(
                        r"(?<![.%_])\b("
                        + "|".join(re.escape(k) for k in scalar_defs)
                        + r")\b",
                        re.IGNORECASE,
                    )
                    expr = pat.sub(
                        lambda m, defs=scalar_defs: (
                            f"({defs[m.group(1).lower()]})"
                        ),
                        expr,
                    )
                if type(lhs).__name__ == "Part_Ref":
                    arr_name = str(lhs.items[0]).lower()
                    idx_items = tuple(
                        re.sub(r"\s+", "", str(x)).lower()
                        for x in lhs.items[1].items
                    )
                    if len(idx_items) != 3 or not all(
                        idx in prod_local_idx for idx in idx_items
                    ):
                        straight_line = False
                        break
                    scratch_defs[(arr_name, idx_items)] = expr
                else:
                    scalar_defs[lhs_str.lower()] = expr

            if not straight_line or not scratch_defs:
                continue

            scratch_names = {arr for arr, _ in scratch_defs}
            # Determine consumer local index variables and map producer->consumer axes
            cons_local_idx: dict[str, tuple[str, int]] = {}
            cons_body_stmts: list[Base] = []
            for stmt in cons_stmts:
                if type(stmt).__name__ == "Assignment_Stmt":
                    lhs_str = str(stmt.items[0]).strip()
                    parsed_idx = _parse_local_index_assignment(
                        lhs_str, str(stmt.items[2]), cons_vars, outer_vars
                    )
                    if parsed_idx is not None:
                        lvar, ivar, _ovar, off = parsed_idx
                        cons_local_idx[lvar] = (ivar, off)
                        continue
                cons_body_stmts.append(stmt)

            prod_to_cons_var = {p_var0: c_var0, p_var1: c_var1, p_var2: c_var2}
            ordered_p_axes = [p_var0, p_var1, p_var2]

            rendered_body: list[str] = []
            valid_consumer = True
            for stmt in cons_body_stmts:
                rendered = str(stmt)
                for ref in sorted(
                    (
                        n
                        for n in walk(stmt)
                        if type(n).__name__ == "Part_Ref"
                        and str(n.items[0]).lower() in scratch_names
                    ),
                    key=lambda n: len(str(n)),
                    reverse=True,
                ):
                    arr_name = str(ref.items[0]).lower()
                    ref_indices = getattr(ref.items[1], "items", ())
                    matching_keys = [
                        k for k in scratch_defs if k[0] == arr_name
                    ]
                    if len(matching_keys) != 1 or len(ref_indices) != 3:
                        valid_consumer = False
                        break
                    _, def_idx_tuple = matching_keys[0]
                    offsets_by_pvar: dict[str, int] = {}
                    for def_lvar, idx_expr in zip(
                        def_idx_tuple, ref_indices, strict=False
                    ):
                        p_var, p_off = prod_local_idx[def_lvar]
                        clean_idx = re.sub(r"\s+", "", str(idx_expr)).lower()
                        # Find matching consumer local index variable
                        matched_off = None
                        for clvar, (_cvar, c_off) in cons_local_idx.items():
                            m = re.fullmatch(
                                rf"{re.escape(clvar)}(?:([+-])(\d+))?",
                                clean_idx,
                            )
                            if m:
                                ref_off = (
                                    0
                                    if m.group(1) is None
                                    else int(m.group(1) + m.group(2))
                                )
                                matched_off = ref_off + (c_off - p_off)
                                break
                        if matched_off is None:
                            valid_consumer = False
                            break
                        offsets_by_pvar[p_var] = matched_off
                    if not valid_consumer:
                        break
                    axis_offsets = [
                        offsets_by_pvar[pvar] for pvar in ordered_p_axes
                    ]
                    expanded = _shift_vars(
                        scratch_defs[(arr_name, def_idx_tuple)],
                        prod_to_cons_var,
                        axis_offsets,
                        ordered_p_axes,
                    )
                    rendered = rendered.replace(str(ref), f"({expanded})")
                if not valid_consumer:
                    break
                rendered_body.append(rendered)

            if not valid_consumer or not rendered_body:
                continue

            lo2 = str(o_b2[0]).strip()
            hi2 = _extract_consumer_upper_bound(
                str(c_b2[1]), o_var2, str(o_b2[1])
            )
            lo1 = str(o_b1[0]).strip()
            hi1 = _extract_consumer_upper_bound(
                str(c_b1[1]), o_var1, str(o_b1[1])
            )
            lo0 = str(o_b0[0]).strip()
            hi0 = _extract_consumer_upper_bound(
                str(c_b0[1]), o_var0, str(o_b0[1])
            )
            replacement = (
                f"    do {c_var2}={lo2},{hi2}\n"
                f"      do {c_var1}={lo1},{hi1}\n"
                f"        do {c_var0}={lo0},{hi0}\n"
                + "\n".join(rendered_body)
                + "\n        enddo\n      enddo\n    enddo\n"
            )
            first = item_span(
                next(
                    n
                    for n in tile.content
                    if type(n).__name__ == "Nonlabel_Do_Stmt"
                )
            )[0]
            last = item_span(tile.content[-1])[1]
            changes.append(
                (
                    first,
                    last,
                    replacement,
                    {"routine": rname, "scratch_arrays": sorted(scratch_names)},
                )
            )

    for first, last, replacement, _meta in sorted(
        changes, key=lambda item: item[0], reverse=True
    ):
        lines[first - 1 : last] = [replacement]
    metadata = [
        meta for _, _, _, meta in sorted(changes, key=lambda item: item[0])
    ]
    return "".join(lines), metadata
