"""AscendC AIV batch-of-rows UB vector-pipe lowering for 2D last-axis row reductions."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.base import ModuleRenderContext
from ninetoothed.backends.emitters.expressions import c_integer_expr
from ninetoothed.backends.emitters.task_launch import allocate_private_symbol
from ninetoothed.ir import ssa

_normalize_dtype = common.normalize_dtype

RV_MAX_ELEMS = 2048
RV_MAX_ROWS = 64
RV_1D_CAP = 128
RV_2D_SLOT_BYTES = RV_MAX_ELEMS * 4    # 8192B (32B-aligned)
RV_1D_SLOT_BYTES = RV_1D_CAP * 4        # 512B  (32B-aligned)
RV_F16_2D_BYTES = RV_MAX_ELEMS * 2     # 4096B (32B-aligned)
RV_MASK_2D_BYTES = RV_MAX_ELEMS        # 2048B (32B-aligned)
RV_UB_BUDGET_BYTES = 176 * 1024        # [0 .. 176 KiB)

_CMP_MODES = {
    "cmp.lt": "CMPMODE::LT",
    "cmp.le": "CMPMODE::LE",
    "cmp.gt": "CMPMODE::GT",
    "cmp.ge": "CMPMODE::GE",
    "cmp.eq": "CMPMODE::EQ",
    "cmp.ne": "CMPMODE::NE",
}


def _c_f32_scalar_literal(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if value == "inf" or (isinstance(value, float) and math.isinf(value) and value > 0):
        return "(::nt_inf())"
    if value == "-inf" or (isinstance(value, float) and math.isinf(value) and value < 0):
        return "(-::nt_inf())"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        fval = float(value)
        if fval == 0.0:
            return "-0.0f" if math.copysign(1.0, fval) < 0 else "0.0f"
        text = repr(fval)
        if "e" not in text and "E" not in text and "." not in text:
            text += ".0"
        return f"{text}f"
    return None


def _s_from_v_barrier() -> tuple[str, ...]:
    return (
        "PipeBarrier<PIPE_ALL>();",
        "SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);",
        "SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);",
        'asm volatile("" ::: "memory");',
    )


def _v_from_s_barrier() -> tuple[str, ...]:
    return (
        'asm volatile("" ::: "memory");',
        "SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);",
        "SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);",
        "PipeBarrier<PIPE_ALL>();",
    )


def try_render_ascendc_row_reduction_fast_path(
    context: ModuleRenderContext,
    *,
    nonoverlap_guard: str,
    can_parallel_sym: str,
    block_id: str,
    block_step: str,
    reserved_names: tuple[str, ...],
) -> str | None:
    """Lower contiguous 2D last-axis row-reduction DAGs to batched AIV Vector-Pipe UB tiles."""
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or nonoverlap_guard == "false":
        return None

    operations = program.blocks[0].operations
    if any(op.regions for op in operations):
        return None

    red_ops = [op for op in operations if op.opcode.startswith("reduce.")]
    if not red_ops:
        return None
    for rop in red_ops:
        if rop.opcode not in {"reduce.sum", "reduce.max", "reduce.min"}:
            return None
        try:
            if int(rop.attrs.get("axis", -1)) != 1:
                return None
        except (TypeError, ValueError):
            return None

    nd_inputs = [n for n in context.variables if context.tensors[n].ndim > 0]
    nd_outputs = [n for n in context.outputs if context.tensors[n].ndim > 0]
    if (
        not nd_inputs
        or not nd_outputs
        or len(nd_inputs) + len(nd_outputs) > 8
        or (set(nd_inputs) & set(nd_outputs))
    ):
        return None

    in_dtypes = {_normalize_dtype(context.tensors[n].dtype) for n in nd_inputs}
    if len(in_dtypes) != 1:
        return None
    io_dtype = next(iter(in_dtypes))
    if io_dtype not in {"float32", "float16"}:
        return None

    out_dtypes = {n: _normalize_dtype(context.tensors[n].dtype) for n in nd_outputs}
    if any(dt not in {io_dtype, "bool"} for dt in out_dtypes.values()):
        return None

    shape_param_set = frozenset(context.shape_params)
    in_2d: list[tuple[str, tuple[str, ...], tuple[str, ...], str]] = []
    in_1d_col: list[tuple[str, tuple[str, ...], tuple[str, ...], str]] = []

    for name in nd_inputs:
        info = context.tensors[name]
        attrs = info.attrs or {}
        if attrs.get("jagged_offsets_param") or attrs.get("jagged_dim") is not None or attrs.get("custom_tiling"):
            return None
        src_ndim = int(attrs.get("source_ndim", info.ndim))
        src_sh = tuple(map(str, attrs.get("source_shape") or info.source_shape or info.shape))
        src_st = tuple(map(str, info.source_strides or attrs.get("source_strides", ())))
        app_sh = tuple(map(str, attrs.get("application_shape", ())))
        lay_ops = tuple(attrs.get("layout_operations", ()))
        if any(not re.fullmatch(r"[A-Za-z_]\w*|\d+", ax) for ax in src_sh):
            return None
        if src_st and len(src_st) != src_ndim:
            return None

        templates = attrs.get("access_templates", ())
        if len(templates) != 1:
            return None
        tmpl_offs = tuple(map(str, templates[0].get("offsets", ())))

        if src_ndim == 2 and lay_ops == ("tile",) and len(app_sh) == 2 and app_sh[0] == "1":
            if (
                len(tmpl_offs) != 2
                or "value_0" not in tmpl_offs[0]
                or "value_1" in tmpl_offs[0]
                or "value_1" not in tmpl_offs[1]
                or "value_0" in tmpl_offs[1]
            ):
                return None
            col_tok = app_sh[1]
            if not ((col_tok.isdecimal() and 1 <= int(col_tok) <= RV_MAX_ELEMS) or col_tok in shape_param_set):
                return None
            in_2d.append((name, src_sh, src_st, col_tok))
        elif (
            src_ndim == 1
            and set(lay_ops) <= {"tile", "expand", "unsqueeze", "_slice_dim"}
            and (
                (len(app_sh) == 1)
                or (len(app_sh) == 2 and app_sh[0] == "1")
            )
        ):
            col_tok = app_sh[-1]
            if not ((col_tok.isdecimal() and 1 <= int(col_tok) <= RV_MAX_ELEMS) or col_tok in shape_param_set):
                return None
            if len(tmpl_offs) != 1:
                return None
            off0 = tmpl_offs[0]
            if len(app_sh) == 1:
                if off0 != "value_0":
                    return None
            else:
                sliced_pat = (
                    rf"outer_index % \(\({re.escape(src_sh[0])}(?: \+ 1 - 1)? "
                    rf"\+ {re.escape(col_tok)} - 1\) // {re.escape(col_tok)}\) "
                    rf"\* {re.escape(col_tok)} \+ value_1"
                )
                if off0 != "value_1" and re.fullmatch(sliced_pat, off0) is None:
                    return None
            in_1d_col.append((name, src_sh, src_st, col_tok))
        else:
            return None

    if not in_2d:
        return None

    ref_in_name, ref_2d_sh, _ref_2d_st, ref_col_tok = in_2d[0]
    ref_rows_expr = ref_2d_sh[0]
    ref_cols_expr = ref_col_tok if ref_col_tok.isdecimal() else ref_2d_sh[1]

    out_2d: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    out_1d_row: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    for name in nd_outputs:
        info = context.tensors[name]
        attrs = info.attrs or {}
        if attrs.get("jagged_offsets_param") or attrs.get("jagged_dim") is not None or attrs.get("custom_tiling"):
            return None
        src_ndim = int(attrs.get("source_ndim", info.ndim))
        src_sh = tuple(map(str, attrs.get("source_shape") or info.source_shape or info.shape))
        src_st = tuple(map(str, info.source_strides or attrs.get("source_strides", ())))
        app_sh = tuple(map(str, attrs.get("application_shape", ())))
        lay_ops = tuple(attrs.get("layout_operations", ()))
        if any(not re.fullmatch(r"[A-Za-z_]\w*|\d+", ax) for ax in src_sh):
            return None
        if src_st and len(src_st) != src_ndim:
            return None
        templates = attrs.get("access_templates", ())
        if len(templates) != 1:
            return None
        tmpl_offs = tuple(map(str, templates[0].get("offsets", ())))
        if src_ndim == 2 and lay_ops == ("tile",) and len(app_sh) == 2 and app_sh[0] == "1":
            if (
                len(tmpl_offs) != 2
                or "value_0" not in tmpl_offs[0]
                or "value_1" in tmpl_offs[0]
                or "value_1" not in tmpl_offs[1]
                or "value_0" in tmpl_offs[1]
            ):
                return None
            out_2d.append((name, src_sh, src_st))
        elif src_ndim == 1 and lay_ops == ("tile",) and app_sh == ("1",):
            if tmpl_offs != ("outer_index + value_0",):
                return None
            out_1d_row.append((name, src_sh, src_st))
        else:
            return None

    if out_2d and out_1d_row:
        return None

    used_syms = list(reserved_names)

    def fresh_sym(prefix: str) -> str:
        sym = allocate_private_symbol(prefix, "", *used_syms)
        used_syms.append(sym)
        return sym

    param_name_set = frozenset((*context.variables, *context.outputs, *context.shape_params))
    spec_by_name = {t.name: t for t in context.kernel.tensors}

    # Domain rank per SSA value: 0 = SCALAR, 1 = ROW_1D, 2 = ROW_2D
    rank_of: dict[str, int] = {}
    scalar_exprs: dict[str, str] = {}
    scalar_decls: list[str] = []
    is_bool_val: set[str] = set()
    bool_consts: dict[str, bool] = {}
    dtype_consts: set[str] = set()

    in_2d_names = {x[0] for x in in_2d}
    in_1d_col_names = {x[0] for x in in_1d_col}
    nd_output_set = set(nd_outputs)

    for iname in (*in_2d_names, *in_1d_col_names):
        rank_of[iname] = 2

    for pname in (*context.variables, *context.shape_params):
        if pname in rank_of or pname in nd_output_set:
            continue
        tinfo = context.tensors.get(pname)
        if tinfo is not None and tinfo.ndim > 0:
            continue
        s_sym = fresh_sym(f"nt_rvs_{pname}")
        scalar_decls.append(f"float {s_sym} = nt_to_float({pname});")
        scalar_exprs[pname] = s_sym
        rank_of[pname] = 0

    for spec in context.kernel.tensors:
        if spec.name in rank_of or spec.name in nd_output_set:
            continue
        if spec.ndim == 0 and spec.value is not None:
            lit = _c_f32_scalar_literal(spec.value)
            if lit is not None:
                s_sym = fresh_sym(f"nt_rvs_{spec.name}")
                scalar_decls.append(f"float {s_sym} = {lit};")
                scalar_exprs[spec.name] = s_sym
                rank_of[spec.name] = 0

    # Planned steps: (rank, kind, res, args)
    planned_steps: list[tuple[int, str, str, tuple[Any, ...]]] = []
    store_sources: dict[str, str] = {}

    def check_float_res(op: ssa.Operation) -> bool:
        if not op.results:
            return False
        dt = op.results[0].type.dtype
        return dt is None or _normalize_dtype(dt) in {"float32", "float16"}

    def is_num_val(name: str) -> bool:
        return name in rank_of and name not in is_bool_val

    for op in operations:
        code = op.opcode
        if code == "dtype.constant":
            if len(op.results) == 1:
                dtype_consts.add(op.results[0].name)
            continue

        if code == "mem.store":
            if (
                op.attrs.get("source")
                or op.attrs.get("indices")
                or len(op.operands) != 2
                or op.operands[1] not in nd_output_set
                or op.operands[1] in store_sources
            ):
                return None
            src_v, out_n = op.operands
            want_rank = 2 if out_2d else 1
            if out_dtypes[out_n] == "bool":
                if src_v not in is_bool_val and src_v not in bool_consts:
                    return None
                if src_v in rank_of and rank_of[src_v] not in {0, want_rank}:
                    return None
            else:
                if not is_num_val(src_v) or rank_of[src_v] not in {0, want_rank}:
                    return None
            store_sources[out_n] = src_v
            continue

        if len(op.results) != 1:
            return None
        res = op.results[0].name

        if code == "arith.constant":
            val = op.attrs.get("value")
            if isinstance(val, bool):
                bool_consts[res] = val
            else:
                lit = _c_f32_scalar_literal(val)
                if lit is None:
                    return None
                scalar_exprs[res] = lit
                rank_of[res] = 0
            continue

        if code == "tensor.zeros":
            if not check_float_res(op):
                return None
            scalar_exprs[res] = "0.0f"
            rank_of[res] = 0
            continue

        if code == "tensor.full":
            if not check_float_res(op):
                return None
            if op.operands:
                if op.operands[0] not in scalar_exprs:
                    return None
                scalar_exprs[res] = scalar_exprs[op.operands[0]]
            else:
                lit = _c_f32_scalar_literal(op.attrs.get("value", 0.0))
                if lit is None:
                    return None
                scalar_exprs[res] = lit
            rank_of[res] = 0
            continue

        if code == "tensor.view":
            if (
                len(op.operands) != 1
                or op.attrs.get("source")
                or op.attrs.get("subscript") != "(:, None)"
                or op.operands[0] not in rank_of
                or rank_of[op.operands[0]] != 1
            ):
                return None
            src_v = op.operands[0]
            rank_of[res] = 1
            if src_v in is_bool_val:
                is_bool_val.add(res)
            planned_steps.append((1, "alias", res, (src_v,)))
            continue

        if code in {"tensor.cast", "arith.cast"}:
            if len(op.operands) not in {1, 2}:
                return None
            if len(op.operands) == 2 and op.operands[1] not in dtype_consts:
                return None
            src_v = op.operands[0]
            raw_dt = op.attrs.get("dtype") or op.results[0].type.dtype
            if raw_dt is None:
                return None
            dt = _normalize_dtype(raw_dt)
            if dt not in {"float32", "float16"}:
                return None
            if src_v in is_bool_val and rank_of.get(src_v, 0) in {1, 2}:
                r_src = rank_of[src_v]
                rank_of[res] = r_src
                planned_steps.append((r_src, "alias", res, (src_v,)))
                continue
            if not is_num_val(src_v):
                return None
            r_src = rank_of[src_v]
            if r_src == 0:
                if dt == "float16":
                    s_sym = fresh_sym("nt_rvs_c")
                    scalar_decls.append(f"float {s_sym} = (float)((half)({scalar_exprs[src_v]}));")
                    scalar_exprs[res] = s_sym
                else:
                    scalar_exprs[res] = scalar_exprs[src_v]
                rank_of[res] = 0
            else:
                rank_of[res] = r_src
                planned_steps.append((r_src, "cast_f16" if dt == "float16" else "alias", res, (src_v,)))
            continue

        if code in {"reduce.sum", "reduce.max", "reduce.min"}:
            if len(op.operands) != 1 or op.operands[0] not in rank_of or rank_of[op.operands[0]] != 2:
                return None
            r_kind = code.split(".", 1)[1]
            if op.operands[0] in is_bool_val:
                res_dt = op.results[0].type.dtype
                if r_kind in {"max", "min"} and (res_dt is None or _normalize_dtype(res_dt) == "bool"):
                    is_bool_val.add(res)
            rank_of[res] = 1
            planned_steps.append((1, f"reduce_{r_kind}", res, (op.operands[0],)))
            continue

        if code in _CMP_MODES:
            if len(op.operands) != 2:
                return None
            lhs, rhs = op.operands
            if not (is_num_val(lhs) and is_num_val(rhs)):
                return None
            target_r = max(rank_of[lhs], rank_of[rhs])
            if target_r == 0:
                return None
            rank_of[res] = target_r
            is_bool_val.add(res)
            planned_steps.append((target_r, "cmp_bool_f32", res, (_CMP_MODES[code], lhs, rhs)))
            continue

        if code in {"arith.and", "arith.bitand", "arith.or", "arith.bitor"}:
            if len(op.operands) != 2:
                return None
            b0, b1 = op.operands
            if not (b0 in is_bool_val and b1 in is_bool_val) or rank_of[b0] != rank_of[b1]:
                return None
            tr = rank_of[b0]
            rank_of[res] = tr
            is_bool_val.add(res)
            bop = "bool_and" if code in {"arith.and", "arith.bitand"} else "bool_or"
            planned_steps.append((tr, bop, res, (b0, b1)))
            continue

        if code == "arith.not":
            if len(op.operands) != 1 or op.operands[0] not in is_bool_val:
                return None
            b0 = op.operands[0]
            tr = rank_of[b0]
            rank_of[res] = tr
            is_bool_val.add(res)
            planned_steps.append((tr, "bool_not", res, (b0,)))
            continue

        if code == "select.where" or (code in {"call.where", "math.where"} and len(op.operands) == 3):
            if len(op.operands) != 3 or not check_float_res(op):
                return None
            cond, yes, no = op.operands
            if not (is_num_val(yes) and is_num_val(no)):
                return None
            if cond in bool_consts:
                chosen = yes if bool_consts[cond] else no
                rank_of[res] = rank_of[chosen]
                if rank_of[chosen] == 0:
                    scalar_exprs[res] = scalar_exprs[chosen]
                else:
                    planned_steps.append((rank_of[chosen], "alias", res, (chosen,)))
                continue
            if cond not in is_bool_val:
                return None
            tr = max(rank_of[cond], rank_of[yes], rank_of[no])
            if tr == 0:
                return None
            rank_of[res] = tr
            planned_steps.append((tr, "where_bool", res, (cond, yes, no)))
            continue

        if code == "arith.neg":
            if len(op.operands) != 1 or not check_float_res(op) or not is_num_val(op.operands[0]):
                return None
            src_v = op.operands[0]
            tr = rank_of[src_v]
            rank_of[res] = tr
            if tr == 0:
                s_sym = fresh_sym("nt_rvs_n")
                scalar_decls.append(f"float {s_sym} = -({scalar_exprs[src_v]});")
                scalar_exprs[res] = s_sym
            else:
                planned_steps.append((tr, "neg", res, (src_v,)))
            continue

        if code in {
            "arith.add",
            "arith.sub",
            "arith.mul",
            "arith.multiply",
            "arith.div",
            "arith.truediv",
            "arith.maximum",
            "arith.max",
            "arith.minimum",
            "arith.min",
        }:
            if len(op.operands) != 2 or not check_float_res(op):
                return None
            lhs, rhs = op.operands
            if not (is_num_val(lhs) and is_num_val(rhs)):
                return None
            short = {
                "arith.add": "add",
                "arith.sub": "sub",
                "arith.mul": "mul",
                "arith.multiply": "mul",
                "arith.div": "div",
                "arith.truediv": "div",
                "arith.maximum": "max",
                "arith.max": "max",
                "arith.minimum": "min",
                "arith.min": "min",
            }[code]
            tr = max(rank_of[lhs], rank_of[rhs])
            rank_of[res] = tr
            if tr == 0:
                if short in {"max", "min"}:
                    s_sym = fresh_sym("nt_rvs_m")
                    scalar_decls.append(f"float {s_sym} = {short}({scalar_exprs[lhs]}, {scalar_exprs[rhs]});")
                else:
                    op_c = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[short]
                    s_sym = fresh_sym("nt_rvs_b")
                    scalar_decls.append(f"float {s_sym} = ({scalar_exprs[lhs]}) {op_c} ({scalar_exprs[rhs]});")
                scalar_exprs[res] = s_sym
            else:
                planned_steps.append((tr, short, res, (lhs, rhs)))
            continue

        if code.startswith(("call.", "math.")):
            fn = code.split(".", 1)[1]
            if not check_float_res(op):
                return None
            if fn in {"max", "maximum", "min", "minimum"} and len(op.operands) == 2:
                lhs, rhs = op.operands
                if not (is_num_val(lhs) and is_num_val(rhs)):
                    return None
                short = "max" if fn in {"max", "maximum"} else "min"
                tr = max(rank_of[lhs], rank_of[rhs])
                rank_of[res] = tr
                if tr == 0:
                    s_sym = fresh_sym("nt_rvs_m")
                    scalar_decls.append(f"float {s_sym} = {short}({scalar_exprs[lhs]}, {scalar_exprs[rhs]});")
                    scalar_exprs[res] = s_sym
                else:
                    planned_steps.append((tr, short, res, (lhs, rhs)))
                continue

            if (
                fn
                in {
                    "abs",
                    "sqrt",
                    "rsqrt",
                    "exp",
                    "exp2",
                    "log",
                    "log2",
                    "log10",
                    "sigmoid",
                    "cosh",
                    "floor",
                    "ceil",
                    "trunc",
                    "nearbyint",
                }
                and len(op.operands) == 1
                and is_num_val(op.operands[0])
                and rank_of[op.operands[0]] in {1, 2}
            ):
                tr = rank_of[op.operands[0]]
                rank_of[res] = tr
                planned_steps.append((tr, fn, res, (op.operands[0],)))
                continue

        return None

    if set(store_sources.keys()) != nd_output_set:
        return None

    # Backward DCE
    live_vals: set[str] = set(store_sources.values())
    pruned_rev: list[tuple[int, str, str, tuple[Any, ...]]] = []
    for tr, kind, res, args in reversed(planned_steps):
        if res not in live_vals:
            continue
        pruned_rev.append((tr, kind, res, args))
        for arg in args:
            if isinstance(arg, str):
                live_vals.add(arg)
    planned_steps = list(reversed(pruned_rev))

    ref_counts: Counter[str] = Counter()
    for _tr, _kind, _res, args in planned_steps:
        for arg in args:
            if isinstance(arg, str) and rank_of.get(arg, 0) in {1, 2}:
                ref_counts[arg] += 1
    for out_val in store_sources.values():
        if rank_of.get(out_val, 0) in {1, 2}:
            ref_counts[out_val] += 1

    active_in_2d = [x for x in in_2d if ref_counts[x[0]] > 0]
    active_in_1d = [x for x in in_1d_col if ref_counts[x[0]] > 0]

    # Separate UB slot pools for ROW_2D (8 KiB) and ROW_1D (256 B)
    slot2d_of: dict[str, int] = {}
    free2d: list[int] = []
    num2d = 0

    slot1d_of: dict[str, int] = {}
    free1d: list[int] = []
    num1d = 0

    def acq2d() -> int:
        nonlocal num2d
        if free2d:
            return free2d.pop()
        idx = num2d
        num2d += 1
        return idx

    def acq1d() -> int:
        nonlocal num1d
        if free1d:
            return free1d.pop()
        idx = num1d
        num1d += 1
        return idx

    pinned_2d_slots: set[int] = set()

    def rel_val(val: str) -> None:
        r = rank_of.get(val, 0)
        if r == 2 and val in slot2d_of:
            ref_counts[val] -= 1
            if ref_counts[val] <= 0:
                s = slot2d_of.pop(val)
                if s not in slot2d_of.values() and s not in pinned_2d_slots:
                    free2d.append(s)
        elif r == 1 and val in slot1d_of:
            ref_counts[val] -= 1
            if ref_counts[val] <= 0:
                s = slot1d_of.pop(val)
                if s not in slot1d_of.values():
                    free1d.append(s)

    # Pin 1D col-broadcast inputs (loaded & tiled once outside row-batch loop!)
    in1d_pinned_slots: dict[str, int] = {}
    for name, _sh, _st, _ct in active_in_1d:
        s = acq2d()
        slot2d_of[name] = s
        in1d_pinned_slots[name] = s
        pinned_2d_slots.add(s)

    in2d_initial_slots: dict[str, int] = {}
    for name, _sh, _st, _ct in active_in_2d:
        s = acq2d()
        slot2d_of[name] = s
        in2d_initial_slots[name] = s
        pinned_2d_slots.add(s)

    syms2d: list[str] = []
    syms1d: list[str] = []

    def sym2d(idx: int) -> str:
        while len(syms2d) <= idx:
            syms2d.append(fresh_sym(f"nt_rv2_{len(syms2d)}"))
        return syms2d[idx]

    def sym1d(idx: int) -> str:
        while len(syms1d) <= idx:
            syms1d.append(fresh_sym(f"nt_rv1_{len(syms1d)}"))
        return syms1d[idx]

    scr0 = fresh_sym("nt_rvscr0")
    scr1 = fresh_sym("nt_rvscr1")
    vmask = fresh_sym("nt_rvmask")
    vhalf = fresh_sym("nt_rvhalf")
    vu8 = fresh_sym("nt_rvu8")

    rows_sym = fresh_sym("nt_rv_rows")
    cols_sym = fresh_sym("nt_rv_cols")
    ok_sym = fresh_sym("nt_rv_ok")
    bmax_sym = fresh_sym("nt_rv_bmax")
    rchunk_sym = fresh_sym("nt_rv_rchunk")
    rstart_sym = fresh_sym("nt_rv_rstart")
    rend_sym = fresh_sym("nt_rv_rend")
    roff_sym = fresh_sym("nt_rv_roff")
    crows_sym = fresh_sym("nt_rv_crows")
    celems_sym = fresh_sym("nt_rv_celems")
    ealign_sym = fresh_sym("nt_rv_ealign")

    has_bool_out = any(dt == "bool" for dt in out_dtypes.values())
    need_mask = False
    need_half = io_dtype == "float16" or has_bool_out
    need_u8 = has_bool_out

    body_ops: list[str] = []

    def mat_in_rank(opnd: str, target_r: int, scratch: str) -> str:
        op_r = rank_of[opnd]
        vlen = ealign_sym if target_r == 2 else "64"
        if op_r == target_r:
            return sym2d(slot2d_of[opnd]) if target_r == 2 else sym1d(slot1d_of[opnd])
        if op_r == 0:
            body_ops.append(f"Duplicate({scratch}, {scalar_exprs[opnd]}, {vlen});")
            body_ops.append("PipeBarrier<PIPE_V>();")
            return scratch
        # Broadcast ROW_1D -> ROW_2D into `scratch`
        s1_sym = sym1d(slot1d_of[opnd])
        body_ops.extend(_s_from_v_barrier())
        body_ops.append(
            f"{{ __ubuf__ const float* nt_src1 = (__ubuf__ const float*){s1_sym}.GetPhyAddr(); "
            f"__ubuf__ float* nt_dst2 = (__ubuf__ float*){scratch}.GetPhyAddr(); "
            f"for (int32_t nt_br = 0; nt_br < {crows_sym}; ++nt_br) {{ "
            f"float nt_bv = nt_src1[nt_br]; "
            f"__ubuf__ float* nt_brow = nt_dst2 + (int64_t)nt_br * {cols_sym}; "
            f"for (int64_t nt_bc = 0; nt_bc < {cols_sym}; ++nt_bc) {{ nt_brow[nt_bc] = nt_bv; }} }} }}"
        )
        body_ops.extend(_v_from_s_barrier())
        return scratch

    for tr, kind, res, args in planned_steps:
        # Restore per-iteration 2D input slot mappings on first step, handled outside loop;
        # note: during compilation `slot2d_of` evolves once across the single loop body template.
        if kind == "alias":
            src_v = args[0]
            if tr == 2:
                slot2d_of[res] = slot2d_of[src_v]
            else:
                slot1d_of[res] = slot1d_of[src_v]
            rel_val(src_v)
            if ref_counts[res] <= 0:
                rel_val(res)
            continue

        if tr == 2:
            dst_idx = acq2d()
            dst = sym2d(dst_idx)
            vlen = ealign_sym
        else:
            dst_idx = acq1d()
            dst = sym1d(dst_idx)
            vlen = "64"

        if kind in {"reduce_sum", "reduce_max", "reduce_min"}:
            src_2d = sym2d(slot2d_of[args[0]])
            body_ops.extend(_s_from_v_barrier())
            if kind == "reduce_sum":
                body_ops.append(
                    f"{{ __ubuf__ const float* nt_rp = (__ubuf__ const float*){src_2d}.GetPhyAddr(); "
                    f"__ubuf__ float* nt_dp = (__ubuf__ float*){dst}.GetPhyAddr(); "
                    f"for (int32_t nt_rr = 0; nt_rr < {crows_sym}; ++nt_rr) {{ "
                    f"__ubuf__ const float* nt_row = nt_rp + (int64_t)nt_rr * {cols_sym}; "
                    f"float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; int64_t nt_rc = 0; "
                    f"for (; nt_rc + 3 < {cols_sym}; nt_rc += 4) {{ "
                    f"a0 += nt_row[nt_rc]; a1 += nt_row[nt_rc + 1]; a2 += nt_row[nt_rc + 2]; a3 += nt_row[nt_rc + 3]; }} "
                    f"float acc = (a0 + a1) + (a2 + a3); "
                    f"for (; nt_rc < {cols_sym}; ++nt_rc) {{ acc += nt_row[nt_rc]; }} "
                    f"nt_dp[nt_rr] = acc; }} }}"
                )
            else:
                init_c = "-::nt_inf()" if kind == "reduce_max" else "::nt_inf()"
                red_fn = "::_nt_reduce_max<float>" if kind == "reduce_max" else "::_nt_reduce_min<float>"
                body_ops.append(
                    f"{{ __ubuf__ const float* nt_rp = (__ubuf__ const float*){src_2d}.GetPhyAddr(); "
                    f"__ubuf__ float* nt_dp = (__ubuf__ float*){dst}.GetPhyAddr(); "
                    f"for (int32_t nt_rr = 0; nt_rr < {crows_sym}; ++nt_rr) {{ "
                    f"__ubuf__ const float* nt_row = nt_rp + (int64_t)nt_rr * {cols_sym}; "
                    f"float acc = {init_c}; "
                    f"for (int64_t nt_rc = 0; nt_rc < {cols_sym}; ++nt_rc) {{ acc = {red_fn}(acc, nt_row[nt_rc]); }} "
                    f"nt_dp[nt_rr] = acc; }} }}"
                )
            body_ops.extend(_v_from_s_barrier())
            rel_val(args[0])
        elif kind == "cast_f16":
            need_half = True
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Cast({vhalf}, {s0}, RoundMode::CAST_RINT, (uint32_t)({vlen}));",
                    "PipeBarrier<PIPE_V>();",
                    f"Cast({dst}, {vhalf}, RoundMode::CAST_NONE, (uint32_t)({vlen}));",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind in {"abs", "relu", "sqrt", "exp", "log"}:
            fn_c = {"abs": "Abs", "relu": "Relu", "sqrt": "Sqrt", "exp": "Exp", "log": "Ln"}[kind]
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend((f"{fn_c}({dst}, {s0}, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(args[0])
        elif kind in {"floor", "ceil", "trunc", "nearbyint"}:
            rm = {
                "floor": "RoundMode::CAST_FLOOR",
                "ceil": "RoundMode::CAST_CEIL",
                "trunc": "RoundMode::CAST_TRUNC",
                "nearbyint": "RoundMode::CAST_RINT",
            }[kind]
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend((f"Cast({dst}, {s0}, {rm}, (uint32_t)({vlen}));", "PipeBarrier<PIPE_V>();"))
            rel_val(args[0])
        elif kind == "neg":
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend((f"Muls({dst}, {s0}, -1.0f, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(args[0])
        elif kind == "exp2":
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Muls({dst}, {s0}, 0.6931471824645996f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Exp({dst}, {dst}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind in {"log2", "log10"}:
            scale = "1.4426950408889634f" if kind == "log2" else "0.4342944819032518f"
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Ln({dst}, {s0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Muls({dst}, {dst}, {scale}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind == "rsqrt":
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Sqrt({scr0}, {s0}, {vlen});",
                    f"Duplicate({scr1}, 1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Div({dst}, {scr1}, {scr0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind == "sigmoid":
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Muls({scr0}, {s0}, -1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Exp({scr0}, {scr0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Adds({scr0}, {scr0}, 1.0f, {vlen});",
                    f"Duplicate({scr1}, 1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Div({dst}, {scr1}, {scr0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind == "cosh":
            s0 = mat_in_rank(args[0], tr, scr0)
            body_ops.extend(
                (
                    f"Abs({scr0}, {s0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Muls({scr0}, {scr0}, 0.5f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Exp({scr0}, {scr0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Mul({scr0}, {scr0}, {scr0}, {vlen});",
                    f"Duplicate({scr1}, 1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Div({dst}, {scr1}, {scr0}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Add({dst}, {scr0}, {dst}, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Muls({dst}, {dst}, 0.5f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(args[0])
        elif kind in {"add", "mul", "max", "min"}:
            lhs, rhs = args
            vec_fn = {"add": "Add", "mul": "Mul", "max": "Max", "min": "Min"}[kind]
            sca_fn = {"add": "Adds", "mul": "Muls", "max": "Maxs", "min": "Mins"}[kind]
            if rank_of[lhs] == 0:
                v_r = mat_in_rank(rhs, tr, scr0)
                body_ops.extend((f"{sca_fn}({dst}, {v_r}, {scalar_exprs[lhs]}, {vlen});", "PipeBarrier<PIPE_V>();"))
            elif rank_of[rhs] == 0:
                v_l = mat_in_rank(lhs, tr, scr0)
                body_ops.extend((f"{sca_fn}({dst}, {v_l}, {scalar_exprs[rhs]}, {vlen});", "PipeBarrier<PIPE_V>();"))
            else:
                v_l = mat_in_rank(lhs, tr, scr0)
                v_r = mat_in_rank(rhs, tr, scr1)
                body_ops.extend((f"{vec_fn}({dst}, {v_l}, {v_r}, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(lhs)
            rel_val(rhs)
        elif kind == "sub":
            lhs, rhs = args
            if rank_of[rhs] == 0:
                v_l = mat_in_rank(lhs, tr, scr0)
                body_ops.extend((f"Adds({dst}, {v_l}, -({scalar_exprs[rhs]}), {vlen});", "PipeBarrier<PIPE_V>();"))
            elif rank_of[lhs] == 0:
                v_r = mat_in_rank(rhs, tr, scr0)
                body_ops.extend(
                    (
                        f"Muls({scr0}, {v_r}, -1.0f, {vlen});",
                        "PipeBarrier<PIPE_V>();",
                        f"Adds({dst}, {scr0}, {scalar_exprs[lhs]}, {vlen});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            else:
                v_l = mat_in_rank(lhs, tr, scr0)
                v_r = mat_in_rank(rhs, tr, scr1)
                body_ops.extend((f"Sub({dst}, {v_l}, {v_r}, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(lhs)
            rel_val(rhs)
        elif kind == "div":
            lhs, rhs = args
            v_l = mat_in_rank(lhs, tr, scr0)
            v_r = mat_in_rank(rhs, tr, scr1)
            body_ops.extend((f"Div({dst}, {v_l}, {v_r}, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(lhs)
            rel_val(rhs)
        elif kind == "cmp_bool_f32":
            need_mask = True
            cmp_mode, lhs, rhs = args
            v_l = mat_in_rank(lhs, tr, scr0)
            v_r = mat_in_rank(rhs, tr, scr1)
            body_ops.extend(
                (
                    f"Compare({vmask}, {v_l}, {v_r}, {cmp_mode}, (uint32_t)({vlen}));",
                    f"Duplicate({scr0}, 1.0f, {vlen});",
                    f"Duplicate({scr1}, 0.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Select({dst}, {vmask}, {scr0}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(lhs)
            rel_val(rhs)
        elif kind in {"bool_and", "bool_or"}:
            b0, b1 = args
            fn_c = "Mul" if kind == "bool_and" else "Max"
            v0 = mat_in_rank(b0, tr, scr0)
            v1 = mat_in_rank(b1, tr, scr1)
            body_ops.extend((f"{fn_c}({dst}, {v0}, {v1}, {vlen});", "PipeBarrier<PIPE_V>();"))
            rel_val(b0)
            rel_val(b1)
        elif kind == "bool_not":
            b0 = args[0]
            v0 = mat_in_rank(b0, tr, scr0)
            body_ops.extend(
                (
                    f"Muls({scr0}, {v0}, -1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Adds({dst}, {scr0}, 1.0f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(b0)
        elif kind == "where_bool":
            need_mask = True
            cond, yes, no = args
            v_c = mat_in_rank(cond, tr, scr0)
            body_ops.extend(
                (
                    f"Duplicate({scr1}, 0.5f, {vlen});",
                    "PipeBarrier<PIPE_V>();",
                    f"Compare({vmask}, {v_c}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            v_y = mat_in_rank(yes, tr, scr0)
            v_n = mat_in_rank(no, tr, scr1)
            body_ops.extend(
                (
                    f"Select({dst}, {vmask}, {v_y}, {v_n}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            rel_val(cond)
            rel_val(yes)
            rel_val(no)
        else:
            return None

        if tr == 2:
            slot2d_of[res] = dst_idx
        else:
            slot1d_of[res] = dst_idx
        if ref_counts[res] <= 0:
            rel_val(res)

    # Materialize outputs
    want_out_rank = 2 if out_2d else 1
    out_vlen = ealign_sym if want_out_rank == 2 else "64"
    out_binding: dict[str, tuple[str, int]] = {}

    for out_name in nd_outputs:
        src_val = store_sources[out_name]
        if want_out_rank == 2 and src_val in slot2d_of:
            s_i = slot2d_of[src_val]
            out_binding[out_name] = (sym2d(s_i), s_i)
        elif want_out_rank == 1 and src_val in slot1d_of:
            s_i = slot1d_of[src_val]
            out_binding[out_name] = (sym1d(s_i), s_i)
        else:
            dup_expr = (
                ("1.0f" if bool_consts[src_val] else "0.0f")
                if src_val in bool_consts
                else scalar_exprs[src_val]
            )
            if want_out_rank == 2:
                s_i = acq2d()
                s_s = sym2d(s_i)
            else:
                s_i = acq1d()
                s_s = sym1d(s_i)
            body_ops.extend((f"Duplicate({s_s}, {dup_expr}, {out_vlen});", "PipeBarrier<PIPE_V>();"))
            out_binding[out_name] = (s_s, s_i)

    # Calculate UB offsets within [0 .. 176 KiB)
    ub_cursor = 0
    off2d = [0] * num2d
    for i in range(num2d):
        off2d[i] = ub_cursor
        ub_cursor += RV_2D_SLOT_BYTES
    scr0_off = ub_cursor
    ub_cursor += RV_2D_SLOT_BYTES
    scr1_off = ub_cursor
    ub_cursor += RV_2D_SLOT_BYTES

    off1d = [0] * num1d
    for i in range(num1d):
        off1d[i] = ub_cursor
        ub_cursor += RV_1D_SLOT_BYTES

    mask_off = ub_cursor
    if need_mask:
        ub_cursor += RV_MASK_2D_BYTES
    half_off = ub_cursor
    if need_half:
        ub_cursor += RV_F16_2D_BYTES
    u8_off = ub_cursor
    if need_u8:
        ub_cursor += RV_MASK_2D_BYTES

    if ub_cursor > RV_UB_BUDGET_BYTES:
        return None

    # Build runtime conditions
    rows_c = c_integer_expr(f"(int64_t)({ref_rows_expr})")
    cols_c = c_integer_expr(f"(int64_t)({ref_cols_expr})")
    cond_terms = [
        can_parallel_sym,
        f"({rows_sym} >= 32)",
        f"({cols_sym} >= 1)",
        f"({cols_sym} <= {RV_MAX_ELEMS})",
        f"(({rows_sym} * {cols_sym}) >= 1024)",
    ]

    for name, sh, st, col_tok in in_2d:
        cond_terms.append(f"(((int64_t)({sh[0]})) == {rows_sym})")
        cond_terms.append(f"(((int64_t)({sh[1]})) == {cols_sym})")
        if col_tok.isdecimal():
            cond_terms.append(f"({cols_sym} == {int(col_tok)})")
        if st:
            cond_terms.append(f"(({sh[0]}) == 1 || ((int64_t)({st[0]})) == {cols_sym})")
            cond_terms.append(f"(({sh[1]}) == 1 || ((int64_t)({st[1]})) == 1)")

    for name, sh, st, col_tok in in_1d_col:
        cond_terms.append(f"(((int64_t)({sh[0]})) == {cols_sym})")
        if col_tok.isdecimal():
            cond_terms.append(f"({cols_sym} == {int(col_tok)})")
        if st:
            cond_terms.append(f"(({sh[0]}) == 1 || ((int64_t)({st[0]})) == 1)")

    for name, sh, st in out_2d:
        cond_terms.append(f"(((int64_t)({sh[0]})) == {rows_sym})")
        cond_terms.append(f"(((int64_t)({sh[1]})) == {cols_sym})")
        if st:
            cond_terms.append(f"(({sh[0]}) == 1 || ((int64_t)({st[0]})) == {cols_sym})")
            cond_terms.append(f"(({sh[1]}) == 1 || ((int64_t)({st[1]})) == 1)")

    for name, sh, st in out_1d_row:
        cond_terms.append(f"(((int64_t)({sh[0]})) == {rows_sym})")
        if st:
            cond_terms.append(f"(({sh[0]}) == 1 || ((int64_t)({st[0]})) == 1)")

    ub_decls = [
        f"LocalTensor<float> {sym2d(i)}(TPosition::VECCALC, {off2d[i]}u, {RV_MAX_ELEMS});"
        for i in range(num2d)
    ]
    ub_decls.append(f"LocalTensor<float> {scr0}(TPosition::VECCALC, {scr0_off}u, {RV_MAX_ELEMS});")
    ub_decls.append(f"LocalTensor<float> {scr1}(TPosition::VECCALC, {scr1_off}u, {RV_MAX_ELEMS});")
    for i in range(num1d):
        ub_decls.append(f"LocalTensor<float> {sym1d(i)}(TPosition::VECCALC, {off1d[i]}u, {RV_1D_CAP});")
    if need_mask:
        ub_decls.append(f"LocalTensor<uint8_t> {vmask}(TPosition::VECCALC, {mask_off}u, {RV_MAX_ELEMS});")
    if need_half:
        ub_decls.append(f"LocalTensor<half> {vhalf}(TPosition::VECCALC, {half_off}u, {RV_MAX_ELEMS});")
    if need_u8:
        ub_decls.append(f"LocalTensor<uint8_t> {vu8}(TPosition::VECCALC, {u8_off}u, {RV_MAX_ELEMS});")

    elem_bytes = 4 if io_dtype == "float32" else 2

    # Preload & replicate 1D column-broadcast inputs (e.g. weight, bias) once before row loop
    preload_1d_lines: list[str] = []
    for idx_c, (cname, _sh, _st, _ct) in enumerate(active_in_1d):
        c_slot = in1d_pinned_slots[cname]
        c_sym = sym2d(c_slot)
        c_off = off2d[c_slot]
        g_s = f"nt_rvgc_{idx_c}"
        u_s = f"nt_rvuc_{idx_c}"
        cp_s = f"nt_rvcpc_{idx_c}"
        preload_1d_lines.extend(
            (
                f"DataCopyExtParams {cp_s}{{1, (uint32_t)({cols_sym} * {elem_bytes}), 0, 0, 0}};",
                "DataCopyPadExtParams<uint8_t> nt_rvpadc" + f"_{idx_c}" + "{false, 0, 0, 0};",
                f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*){cname});",
            )
        )
        if io_dtype == "float32":
            preload_1d_lines.extend(
                (
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {c_off}u, {RV_2D_SLOT_BYTES});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyPad({u_s}, {g_s}, {cp_s}, nt_rvpadc_{idx_c});",
                )
            )
        else:
            preload_1d_lines.extend(
                (
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {half_off}u, {RV_F16_2D_BYTES});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyPad({u_s}, {g_s}, {cp_s}, nt_rvpadc_{idx_c});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"Cast({c_sym}, {vhalf}, RoundMode::CAST_NONE, (uint32_t)((({cols_sym} + 63) / 64) * 64));",
                    "PipeBarrier<PIPE_V>();",
                )
            )
        preload_1d_lines.extend(_s_from_v_barrier())
        preload_1d_lines.append(
            f"{{ __ubuf__ float* nt_cp = (__ubuf__ float*){c_sym}.GetPhyAddr(); "
            f"for (int64_t nt_cr = 1; nt_cr < {bmax_sym}; ++nt_cr) {{ "
            f"__ubuf__ float* nt_cdst = nt_cp + nt_cr * {cols_sym}; "
            f"for (int64_t nt_cc = 0; nt_cc < {cols_sym}; ++nt_cc) {{ nt_cdst[nt_cc] = nt_cp[nt_cc]; }} }} }}"
        )
        preload_1d_lines.extend(_v_from_s_barrier())

    copy_in_lines: list[str] = [
        f"DataCopyExtParams nt_rvcp_in{{1, (uint32_t)({celems_sym} * {elem_bytes}), 0, 0, 0}};",
        "DataCopyPadExtParams<uint8_t> nt_rvpad_in{false, 0, 0, 0};",
        "PipeBarrier<PIPE_ALL>();",
    ]
    for idx_in, (iname, _sh, _st, _ct) in enumerate(active_in_2d):
        s_idx = in2d_initial_slots[iname]
        s_off = off2d[s_idx]
        g_s = f"nt_rvgin_{idx_in}"
        u_s = f"nt_rvuin_{idx_in}"
        if io_dtype == "float32":
            copy_in_lines.extend(
                (
                    f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*)({iname} + {roff_sym} * {cols_sym}));",
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {s_off}u, {RV_2D_SLOT_BYTES});",
                    f"DataCopyPad({u_s}, {g_s}, nt_rvcp_in, nt_rvpad_in);",
                )
            )
        else:
            copy_in_lines.extend(
                (
                    f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*)({iname} + {roff_sym} * {cols_sym}));",
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {half_off}u, {RV_F16_2D_BYTES});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyPad({u_s}, {g_s}, nt_rvcp_in, nt_rvpad_in);",
                    "PipeBarrier<PIPE_ALL>();",
                    f"Cast({sym2d(s_idx)}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){ealign_sym});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
    copy_in_lines.append("PipeBarrier<PIPE_ALL>();")

    copy_out_lines: list[str] = ["PipeBarrier<PIPE_ALL>();"]
    out_cnt_expr = celems_sym if want_out_rank == 2 else crows_sym
    out_ptr_step = f"({roff_sym} * {cols_sym})" if want_out_rank == 2 else roff_sym
    out_slot_cap_bytes = RV_2D_SLOT_BYTES if want_out_rank == 2 else RV_1D_SLOT_BYTES

    for idx_out, out_name in enumerate(nd_outputs):
        out_s_sym, out_s_idx = out_binding[out_name]
        out_off_b = off2d[out_s_idx] if want_out_rank == 2 else off1d[out_s_idx]
        out_dt = out_dtypes[out_name]
        g_s = f"nt_rvgout_{idx_out}"
        u_s = f"nt_rvuout_{idx_out}"
        cp_s = f"nt_rvcp_out_{idx_out}"
        if out_dt == "bool":
            copy_out_lines.extend(
                (
                    f"Cast({vhalf}, {out_s_sym}, RoundMode::CAST_NONE, (uint32_t)({out_vlen}));",
                    "PipeBarrier<PIPE_V>();",
                    f"Cast({vu8}, {vhalf}, RoundMode::CAST_NONE, (uint32_t)({out_vlen}));",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyExtParams {cp_s}{{1, (uint32_t)({out_cnt_expr} * 1), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {out_ptr_step}));",
                    f"DataCopyPad({g_s}, {vu8}, {cp_s});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )
        elif out_dt == "float32":
            copy_out_lines.extend(
                (
                    f"DataCopyExtParams {cp_s}{{1, (uint32_t)({out_cnt_expr} * 4), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {out_ptr_step}));",
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {out_off_b}u, {out_slot_cap_bytes});",
                    f"DataCopyPad({g_s}, {u_s}, {cp_s});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )
        else:
            copy_out_lines.extend(
                (
                    f"Cast({vhalf}, {out_s_sym}, RoundMode::CAST_RINT, (uint32_t)({out_vlen}));",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyExtParams {cp_s}{{1, (uint32_t)({out_cnt_expr} * 2), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_s}; {g_s}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {out_ptr_step}));",
                    f"LocalTensor<uint8_t> {u_s}(TPosition::VECCALC, {half_off}u, {RV_F16_2D_BYTES});",
                    f"DataCopyPad({g_s}, {u_s}, {cp_s});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )

    loop_body = "\n".join(
        [
            f"int32_t {crows_sym} = (int32_t)(({rend_sym} - {roff_sym}) < {bmax_sym} ? ({rend_sym} - {roff_sym}) : {bmax_sym});",
            f"int32_t {celems_sym} = (int32_t)((int64_t){crows_sym} * {cols_sym});",
            f"int32_t {ealign_sym} = (({celems_sym} + 63) / 64) * 64;",
            *copy_in_lines,
            *body_ops,
            *copy_out_lines,
        ]
    )

    rv_block = "\n".join(
        [
            f"int64_t {rows_sym} = ({can_parallel_sym}) ? ({rows_c}) : 0;",
            f"int64_t {cols_sym} = ({can_parallel_sym}) ? ({cols_c}) : 0;",
            f"bool {ok_sym} = {' && '.join(dict.fromkeys(cond_terms))};",
            f"if ({ok_sym}) {{",
            *(f"    {ln}" for ln in scalar_decls),
            *(f"    {ln}" for ln in ub_decls),
            f"    int64_t {bmax_sym} = {RV_MAX_ELEMS} / {cols_sym};",
            f"    if ({bmax_sym} > {RV_MAX_ROWS}) {{ {bmax_sym} = {RV_MAX_ROWS}; }}",
            f"    if ({bmax_sym} < 1) {{ {bmax_sym} = 1; }}",
            *(f"    {ln}" for ln in preload_1d_lines),
            f"    int64_t {rchunk_sym} = ((({rows_sym} + {block_step} - 1) / {block_step} + {bmax_sym} - 1) / {bmax_sym}) * {bmax_sym};",
            f"    if ({rchunk_sym} < 1) {{ {rchunk_sym} = 1; }}",
            f"    int64_t {rstart_sym} = {block_id} * {rchunk_sym};",
            f"    int64_t {rend_sym} = {rstart_sym} + {rchunk_sym};",
            f"    if ({rend_sym} > {rows_sym}) {{ {rend_sym} = {rows_sym}; }}",
            f"    for (int64_t {roff_sym} = {rstart_sym}; {roff_sym} < {rend_sym}; {roff_sym} += {bmax_sym}) {{",
            *(f"        {ln}" for ln in loop_body.splitlines()),
            "    }",
            "}",
        ]
    )

    return rv_block
