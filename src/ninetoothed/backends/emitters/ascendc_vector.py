"""AscendC AIV 256B hardware vector-pipe fast path for contiguous elementwise DAGs."""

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

VEC_TILE_ELEMS = 2048
VEC_F32_SLOT_BYTES = VEC_TILE_ELEMS * 4  # 8192B (32B-aligned)
VEC_F16_SLOT_BYTES = VEC_TILE_ELEMS * 2  # 4096B (32B-aligned)
VEC_MASK_SLOT_BYTES = VEC_TILE_ELEMS     # 2048B (32B-aligned)
VEC_UB_BUDGET_BYTES = 176 * 1024         # [0 .. 176 KiB), disjoint from [176 KiB .. 192 KiB)

_CMP_MODES = {
    "cmp.lt": "CMPMODE::LT",
    "cmp.le": "CMPMODE::LE",
    "cmp.gt": "CMPMODE::GT",
    "cmp.ge": "CMPMODE::GE",
    "cmp.eq": "CMPMODE::EQ",
    "cmp.ne": "CMPMODE::NE",
}

_BOOL_AND_OPS = {"arith.and", "arith.bitand", "arith.bitwise_and"}
_BOOL_OR_OPS = {"arith.or", "arith.bitor", "arith.bitwise_or"}
_BOOL_XOR_OPS = {"arith.xor", "arith.bitxor", "arith.bitwise_xor"}
_BOOL_BIN_OPS = _BOOL_AND_OPS | _BOOL_OR_OPS | _BOOL_XOR_OPS
_BOOL_NOT_OPS = {"arith.not", "arith.bitnot", "arith.bitwise_not"}

_INVERTED_ZERO_POS = {"cmp.gt", "cmp.ge"}
_INVERTED_ZERO_NEG = {"cmp.lt", "cmp.le"}

_VEC_UNARY_MATH_FNS = frozenset(
    {
        "abs",
        "sqrt",
        "rsqrt",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "sigmoid",
        "cosh",
        "sinh",
        "tanh",
        "erf",
        "erfc",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "floor",
        "ceil",
        "trunc",
        "nearbyint",
        "isnan",
        "isfinite",
    }
)

_SCALAR_MATH_DIRECT = {
    "abs": "nt_fabs",
    "sqrt": "sqrt",
    "rsqrt": "nt_rsqrt",
    "exp": "nt_exp",
    "exp2": "nt_exp2",
    "expm1": "nt_expm1",
    "log": "nt_log",
    "log1p": "nt_log1p",
    "log2": "nt_log2",
    "log10": "nt_log10",
    "sigmoid": "nt_sigmoid",
    "cosh": "nt_cosh",
    "sinh": "nt_sinh",
    "tanh": "nt_tanh",
    "erf": "nt_erf",
    "sin": "nt_sin",
    "cos": "nt_cos",
    "tan": "nt_tan",
    "asin": "nt_asin",
    "acos": "nt_acos",
    "atan": "nt_atan",
    "floor": "nt_floor",
    "ceil": "nt_ceil",
    "nearbyint": "nt_nearbyint",
}


def _c_f32_literal(value: float) -> str:
    if value == 0.0:
        return "-0.0f" if math.copysign(1.0, value) < 0 else "0.0f"
    text = repr(float(value))
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return f"{text}f"


def _c_f32_scalar_literal(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if value == "inf" or (isinstance(value, float) and math.isinf(value) and value > 0):
        return "(::nt_inf())"
    if value == "-inf" or (isinstance(value, float) and math.isinf(value) and value < 0):
        return "(-::nt_inf())"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return _c_f32_literal(float(value))
    return None


def _render_scalar_unary_math_expr(fn: str, arg_expr: str) -> str | None:
    helper = _SCALAR_MATH_DIRECT.get(fn)
    if helper is not None:
        return f"{helper}({arg_expr})"
    if fn == "erfc":
        return f"(1.0f - nt_erf({arg_expr}))"
    if fn == "trunc":
        return f"(({arg_expr}) < 0.0f ? nt_ceil({arg_expr}) : nt_floor({arg_expr}))"
    if fn == "isnan":
        return f"(({arg_expr}) != ({arg_expr}) ? 1.0f : 0.0f)"
    if fn == "isfinite":
        return f"(nt_fabs({arg_expr}) < nt_inf() ? 1.0f : 0.0f)"
    return None


def _emit_atan_unit_horner(
    dst: str,
    u_reg: str,
    vlen: str,
    scr1: str,
    scr2: str,
    vmask: str,
) -> tuple[str, ...]:
    """Evaluate atan(u) for u in [0, 1] into `dst` (clobbers `u_reg`, `scr1`, `scr2`, `vmask`)."""
    return (
        f"Duplicate({scr1}, 0.41421356f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Compare({vmask}, {u_reg}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
        f"Adds({scr1}, {u_reg}, -1.0f, {vlen});",
        f"Adds({scr2}, {u_reg}, 1.0f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Div({scr1}, {scr1}, {scr2}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Select({u_reg}, {vmask}, {scr1}, {u_reg}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
        "PipeBarrier<PIPE_V>();",
        f"Mul({scr1}, {u_reg}, {u_reg}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Muls({dst}, {scr1}, 0.0028662257f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, -0.0161657367f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, 0.0429096138f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, -0.0752896400f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, 0.1065626393f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, -0.1420889944f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, 0.1999355085f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({dst}, {dst}, -0.3333314528f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {scr1}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Mul({dst}, {dst}, {u_reg}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Add({dst}, {dst}, {u_reg}, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Adds({scr1}, {dst}, 0.7853981633974483f, {vlen});",
        "PipeBarrier<PIPE_V>();",
        f"Select({dst}, {vmask}, {scr1}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
        "PipeBarrier<PIPE_V>();",
    )


def _emit_vec_unary_math(
    kind: str,
    dst: str,
    s0: str,
    vlen: str,
    scr0: str,
    scr1: str,
    scr2: str,
    vmask: str,
) -> tuple[tuple[str, ...], bool, bool] | None:
    """Emit V-pipe instructions for unary `kind(s0) -> dst`.

    `s0` is read-only and guaranteed distinct from `dst`, `scr0`, `scr1`, `scr2`.
    Returns `(lines, uses_mask, uses_scr2)`.
    """
    if kind in {"abs", "relu", "sqrt", "exp", "log"}:
        fn_c = {"abs": "Abs", "relu": "Relu", "sqrt": "Sqrt", "exp": "Exp", "log": "Ln"}[kind]
        return ((f"{fn_c}({dst}, {s0}, {vlen});", "PipeBarrier<PIPE_V>();"), False, False)

    if kind in {"floor", "ceil", "trunc", "nearbyint"}:
        rm = {
            "floor": "RoundMode::CAST_FLOOR",
            "ceil": "RoundMode::CAST_CEIL",
            "trunc": "RoundMode::CAST_TRUNC",
            "nearbyint": "RoundMode::CAST_RINT",
        }[kind]
        return (
            (f"Cast({dst}, {s0}, {rm}, (uint32_t)({vlen}));", "PipeBarrier<PIPE_V>();"),
            False,
            False,
        )

    if kind == "neg":
        return ((f"Muls({dst}, {s0}, -1.0f, {vlen});", "PipeBarrier<PIPE_V>();"), False, False)

    if kind == "exp2":
        return (
            (
                f"Muls({dst}, {s0}, 0.6931471824645996f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Exp({dst}, {dst}, {vlen});",
                "PipeBarrier<PIPE_V>();",
            ),
            False,
            False,
        )

    if kind in {"log2", "log10"}:
        scale = "1.4426950408889634f" if kind == "log2" else "0.4342944819032518f"
        return (
            (
                f"Ln({dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({dst}, {dst}, {scale}, {vlen});",
                "PipeBarrier<PIPE_V>();",
            ),
            False,
            False,
        )

    if kind == "rsqrt":
        return (
            (
                f"Sqrt({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Div({dst}, {scr1}, {scr0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
            ),
            False,
            False,
        )

    if kind == "sigmoid":
        return (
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
            ),
            False,
            False,
        )

    if kind == "cosh":
        return (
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
            ),
            False,
            False,
        )

    if kind == "isnan":
        return (
            (
                f"Compare({vmask}, {s0}, {s0}, CMPMODE::EQ, (uint32_t)({vlen}));",
                f"Duplicate({scr0}, 0.0f, {vlen});",
                f"Duplicate({scr1}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr0}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            False,
        )

    if kind == "isfinite":
        return (
            (
                f"Abs({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, (::nt_inf()), {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                f"Duplicate({scr0}, 1.0f, {vlen});",
                f"Duplicate({scr1}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr0}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            False,
        )

    if kind in {"erf", "erfc"}:
        common_erfc = (
            f"Abs({scr0}, {s0}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr1}, {scr0}, 0.3275911f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, 1.0f, {vlen});",
            f"Duplicate({scr2}, 1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Div({scr1}, {scr2}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Muls({dst}, {scr1}, 1.061405429f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, -1.453152027f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, 1.421413741f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, -0.284496736f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, 0.254829592f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {scr0}, {scr0}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr1}, {scr1}, -1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Exp({scr1}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
        )
        if kind == "erf":
            tail = (
                f"Muls({scr0}, {scr1}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr0}, {scr0}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr2}, {scr0}, -1.0f, {vlen});",
                f"Duplicate({scr1}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr2}, {scr0}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            )
        else:
            tail = (
                f"Muls({scr0}, {scr1}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr0}, {scr0}, 2.0f, {vlen});",
                f"Duplicate({scr2}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {scr2}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr0}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            )
        return ((*common_erfc, *tail), True, True)

    if kind == "tanh":
        return (
            (
                f"Abs({scr0}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr0}, {scr0}, -2.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Exp({scr0}, {scr0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr1}, {scr0}, 1.0f, {vlen});",
                f"Muls({scr0}, {scr0}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr0}, {scr0}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Div({scr0}, {scr0}, {scr1}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr1}, {scr0}, -1.0f, {vlen});",
                f"Duplicate({scr2}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {scr2}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr1}, {scr0}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            True,
        )

    if kind == "sinh":
        return (
            (
                f"Abs({scr0}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr1}, {scr0}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Exp({scr1}, {scr1}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({scr1}, {scr1}, {scr1}, {vlen});",
                f"Duplicate({scr2}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Div({scr2}, {scr2}, {scr1}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Sub({scr1}, {scr1}, {scr2}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr1}, {scr1}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr2}, {scr1}, -1.0f, {vlen});",
                f"Duplicate({dst}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {dst}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({scr2}, {vmask}, {scr2}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Mul({scr1}, {s0}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({dst}, {scr1}, 0.0001984126984f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.008333333333f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {scr1}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.1666666667f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {scr1}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Add({dst}, {dst}, {s0}, {vlen});",
                f"Duplicate({scr1}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr2}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            True,
        )

    if kind == "expm1":
        return (
            (
                f"Exp({scr2}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr2}, {scr2}, -1.0f, {vlen});",
                f"Muls({dst}, {s0}, 0.001388888889f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.008333333333f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.04166666667f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.1666666667f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({dst}, {dst}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Mul({dst}, {dst}, {s0}, {vlen});",
                f"Abs({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr2}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            True,
        )

    if kind == "log1p":
        return (
            (
                f"Adds({scr0}, {s0}, 1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr1}, {scr0}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Sub({scr1}, {scr1}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Div({scr1}, {scr1}, {scr0}, {vlen});",
                f"Ln({scr2}, {scr0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Sub({scr2}, {scr2}, {scr1}, {vlen});",
                f"Mul({dst}, {s0}, {s0}, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Muls({dst}, {dst}, -0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Add({dst}, {s0}, {dst}, {vlen});",
                f"Abs({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, 1.0e-4f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr2}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            ),
            True,
            True,
        )

    if kind in {"sin", "cos", "tan"}:
        # Quadrant reduction modulo pi/2 (16+16+24-bit Cody-Waite split, exact to 53+ bits for |k|<=2048).
        sincos_prep = (
            f"Muls({scr0}, {s0}, 0.6366197723675814f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Cast({scr0}, {scr0}, RoundMode::CAST_RINT, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr1}, {scr0}, 1.57080078125f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Sub({scr1}, {s0}, {scr1}, {vlen});",
            f"Muls({scr2}, {scr0}, -4.45445766672492e-6f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Sub({scr1}, {scr1}, {scr2}, {vlen});",
            f"Muls({scr2}, {scr0}, 2.5632829192545614e-12f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Sub({scr1}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr2}, {scr1}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            # dst = sin(r), scr1 = cos(r), scr0 = k
            f"Muls({dst}, {scr2}, -0.00019840874f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, 0.0083333310f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({dst}, {dst}, -0.16666667f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Add({dst}, {dst}, {scr1}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr1}, {scr2}, 2.4760495e-5f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, -0.0013888378f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, 0.041666638f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, -0.5f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, 1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
        )
        if kind in {"sin", "cos"}:
            shift_k = (f"Adds({scr0}, {scr0}, 1.0f, {vlen});", "PipeBarrier<PIPE_V>();") if kind == "cos" else ()
            quad_sel = (
                *shift_k,
                f"Muls({scr0}, {scr0}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Cast({scr2}, {scr0}, RoundMode::CAST_FLOOR, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr0}, {scr2}, CMPMODE::EQ, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr2}, {scr2}, 0.5f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Cast({scr0}, {scr2}, RoundMode::CAST_FLOOR, (uint32_t)({vlen}));",
                f"Muls({scr1}, {dst}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {scr2}, {scr0}, CMPMODE::EQ, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            )
            return ((*sincos_prep, *quad_sel), True, True)
        # tan(x) = is_k_even ? (sin_r / cos_r) : (-cos_r / sin_r)
        tan_sel = (
            f"Muls({scr0}, {scr0}, 0.5f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Cast({scr2}, {scr0}, RoundMode::CAST_FLOOR, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Compare({vmask}, {scr0}, {scr2}, CMPMODE::EQ, (uint32_t)({vlen}));",
            f"Muls({scr0}, {scr1}, -1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Select({scr0}, {vmask}, {dst}, {scr0}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            f"Select({scr2}, {vmask}, {scr1}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Div({dst}, {scr0}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
        )
        return ((*sincos_prep, *tan_sel), True, True)

    if kind == "atan":
        prep = (
            f"Abs({scr0}, {s0}, {vlen});",
            f"Duplicate({scr1}, 1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
            f"Maxs({scr2}, {scr0}, 1.0e-30f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Div({scr2}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Select({scr0}, {vmask}, {scr2}, {scr0}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
        )
        horner = _emit_atan_unit_horner(dst, scr0, vlen, scr1, scr2, vmask)
        post = (
            f"Abs({scr0}, {s0}, {vlen});",
            f"Duplicate({scr1}, 1.0f, {vlen});",
            f"Muls({scr2}, {dst}, -1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr2}, {scr2}, 1.5707963267948966f, {vlen});",
            f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Select({dst}, {vmask}, {scr2}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr0}, {dst}, -1.0f, {vlen});",
            f"Duplicate({scr1}, 0.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Compare({vmask}, {s0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
            f"Select({dst}, {vmask}, {scr0}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
        )
        return ((*prep, *horner, *post), True, True)

    if kind in {"asin", "acos"}:
        prep = (
            f"Abs({scr0}, {s0}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Muls({scr1}, {scr0}, -1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Adds({scr1}, {scr1}, 1.0f, {vlen});",
            f"Adds({scr2}, {scr0}, 1.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Mul({scr1}, {scr1}, {scr2}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Maxs({scr1}, {scr1}, 0.0f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Sqrt({scr1}, {scr1}, {vlen});",
            f"Duplicate({scr2}, 0.70710678f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Compare({vmask}, {scr0}, {scr2}, CMPMODE::GT, (uint32_t)({vlen}));",
            f"Maxs({scr2}, {scr0}, 0.5f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Div({scr2}, {scr1}, {scr2}, {vlen});",
            f"Maxs({dst}, {scr1}, 0.5f, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Div({dst}, {scr0}, {dst}, {vlen});",
            "PipeBarrier<PIPE_V>();",
            f"Select({scr0}, {vmask}, {scr2}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
            "PipeBarrier<PIPE_V>();",
        )
        horner = _emit_atan_unit_horner(dst, scr0, vlen, scr1, scr2, vmask)
        if kind == "asin":
            post = (
                f"Abs({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, 0.70710678f, {vlen});",
                f"Muls({scr2}, {dst}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr2}, {scr2}, 1.5707963267948966f, {vlen});",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr2}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr0}, {dst}, -1.0f, {vlen});",
                f"Duplicate({scr1}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr0}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            )
        else:
            post = (
                f"Abs({scr0}, {s0}, {vlen});",
                f"Duplicate({scr1}, 0.70710678f, {vlen});",
                f"Muls({scr2}, {dst}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr2}, {scr2}, 1.5707963267948966f, {vlen});",
                f"Compare({vmask}, {scr0}, {scr1}, CMPMODE::GT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {dst}, {scr2}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Muls({scr0}, {dst}, -1.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Adds({scr0}, {scr0}, 3.141592653589793f, {vlen});",
                f"Duplicate({scr1}, 0.0f, {vlen});",
                "PipeBarrier<PIPE_V>();",
                f"Compare({vmask}, {s0}, {scr1}, CMPMODE::LT, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
                f"Select({dst}, {vmask}, {scr0}, {dst}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)({vlen}));",
                "PipeBarrier<PIPE_V>();",
            )
        return ((*prep, *horner, *post), True, True)

    return None


def _is_zero_literal_op(name: str, op_map: dict[str, ssa.Operation]) -> bool:
    op = op_map.get(name)
    if op is None:
        return False
    if op.opcode == "tensor.zeros":
        return True
    if op.opcode in {"arith.constant", "tensor.full"} and not op.operands:
        val = op.attrs.get("value")
        return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == 0.0
    return False


def _is_only_zero_compared(
    target_name: str,
    operations: tuple[ssa.Operation, ...] | list[ssa.Operation],
    op_map: dict[str, ssa.Operation],
) -> bool:
    """True when `target_name` is ONLY referenced in `cmp.eq` / `cmp.ne` against literal 0."""
    used = False
    for op in operations:
        if target_name not in op.operands:
            continue
        used = True
        if op.opcode not in {"cmp.eq", "cmp.ne"} or len(op.operands) != 2:
            return False
        lhs, rhs = op.operands
        if lhs == target_name and rhs == target_name:
            return False
        other = rhs if lhs == target_name else lhs
        if not _is_zero_literal_op(other, op_map):
            return False
    return used


def _negated_operand(name: str, op_map: dict[str, ssa.Operation]) -> str | None:
    op = op_map.get(name)
    if op is None:
        return None
    if op.opcode == "arith.neg" and len(op.operands) == 1:
        return op.operands[0]
    if op.opcode == "arith.sub" and len(op.operands) == 2 and _is_zero_literal_op(op.operands[0], op_map):
        return op.operands[1]
    return None


def _match_special_where(
    cond_name: str,
    yes_name: str,
    no_name: str,
    op_map: dict[str, ssa.Operation],
) -> tuple[str, str] | None:
    """Recognize exact single-instruction Abs / Relu patterns in select.where."""
    cmp_op = op_map.get(cond_name)
    if cmp_op is None or cmp_op.opcode not in _CMP_MODES or len(cmp_op.operands) != 2:
        return None
    lhs, rhs = cmp_op.operands
    code = cmp_op.opcode
    if not _is_zero_literal_op(rhs, op_map):
        return None

    if code in _INVERTED_ZERO_NEG and no_name == lhs and _negated_operand(yes_name, op_map) == lhs:
        return ("abs", lhs)
    if code in _INVERTED_ZERO_POS and yes_name == lhs and _negated_operand(no_name, op_map) == lhs:
        return ("abs", lhs)

    if code in _INVERTED_ZERO_POS and yes_name == lhs and _is_zero_literal_op(no_name, op_map):
        return ("relu", lhs)
    if code in _INVERTED_ZERO_NEG and no_name == lhs and _is_zero_literal_op(yes_name, op_map):
        return ("relu", lhs)

    return None


def _nd_tensor_eligible(info) -> tuple[int, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    attrs = info.attrs or {}
    if (
        attrs.get("jagged_offsets_param")
        or attrs.get("jagged_dim") is not None
        or attrs.get("custom_tiling")
        or tuple(attrs.get("layout_operations", ())) != ("tile",)
    ):
        return None

    src_ndim = int(attrs.get("source_ndim", info.ndim))
    src_shape = tuple(map(str, attrs.get("source_shape") or info.source_shape or info.shape))
    src_strides = tuple(map(str, info.source_strides or attrs.get("source_strides", ())))
    app_shape = tuple(map(str, attrs.get("application_shape", ())))
    templates = attrs.get("access_templates", ())

    if (
        src_ndim < 1
        or len(src_shape) != src_ndim
        or (src_strides and len(src_strides) != src_ndim)
        or not app_shape
        or len(templates) != 1
        or tuple(map(str, templates[0].get("shape", ()))) != app_shape
        or any(not re.fullmatch(r"[A-Za-z_]\w*|\d+", ax) for ax in src_shape)
        or any(not ax.isdecimal() or int(ax) <= 0 for ax in app_shape)
    ):
        return None

    return src_ndim, src_shape, src_strides, app_shape


def try_render_ascendc_vector_fast_path(
    context: ModuleRenderContext,
    *,
    nonoverlap_guard: str,
    can_parallel_sym: str,
    block_id: str,
    block_step: str,
    reserved_names: tuple[str, ...],
) -> str | None:
    """Return an `if (nt_vec_ok) { ... }` block using AscendC V-pipe, or None."""
    program = context.kernel.ssa
    if (
        program is None
        or len(program.blocks) != 1
        or nonoverlap_guard == "false"
        or context.lowering_plans.get("scalar_tiles") is not None
    ):
        return None

    operations = program.blocks[0].operations
    if any(op.regions for op in operations):
        return None

    nd_inputs = [n for n in context.variables if context.tensors[n].ndim > 0]
    nd_outputs = [n for n in context.outputs if context.tensors[n].ndim > 0]
    if (
        not nd_outputs
        or len(nd_inputs) + len(nd_outputs) > 10
        or (set(nd_inputs) & set(nd_outputs))
    ):
        return None

    op_map = {res.name: op for op in operations for res in op.results}
    in_dtypes_by_name = {n: _normalize_dtype(context.tensors[n].dtype) for n in nd_inputs}
    out_dtypes_by_name = {n: _normalize_dtype(context.tensors[n].dtype) for n in nd_outputs}

    for n, dt in in_dtypes_by_name.items():
        if dt == "int32" and not _is_only_zero_compared(n, operations, op_map):
            return None

    float_dtypes = {
        dt for dt in in_dtypes_by_name.values() if dt not in {"bool", "int32"}
    } | {
        dt for dt in out_dtypes_by_name.values() if dt != "bool"
    }
    if len(float_dtypes) > 1:
        return None
    io_dtype = next(iter(float_dtypes)) if float_dtypes else "float32"
    if io_dtype not in {"float32", "float16"}:
        return None
    if any(dt not in {io_dtype, "bool", "int32"} for dt in in_dtypes_by_name.values()):
        return None
    if any(dt not in {io_dtype, "bool"} for dt in out_dtypes_by_name.values()):
        return None

    layout_facts: dict[str, tuple[int, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
    for name in (*nd_inputs, *nd_outputs):
        fact = _nd_tensor_eligible(context.tensors[name])
        if fact is None:
            return None
        layout_facts[name] = fact

    ref_name = nd_outputs[0]
    ref_ndim, ref_shape, _ref_strides, ref_app_shape = layout_facts[ref_name]
    for name, (ndim, _sh, _st, app_sh) in layout_facts.items():
        if ndim != ref_ndim or app_sh != ref_app_shape:
            return None

    nd_input_set = set(nd_inputs)
    nd_output_set = set(nd_outputs)

    scalar_exprs: dict[str, str] = {}
    scalar_decls: list[str] = []
    vec_values: set[str] = set()
    cmp_producers: dict[str, tuple[str, str, str]] = {}
    bool_vec_values: set[str] = set()
    zero_one_vec_values: set[str] = set()
    bool_consts: dict[str, bool] = {}
    dtype_consts: set[str] = set()

    used_syms = list(reserved_names)

    def fresh_sym(prefix: str) -> str:
        sym = allocate_private_symbol(prefix, "", *used_syms)
        used_syms.append(sym)
        return sym

    for inp in program.inputs:
        iname = inp.name
        if iname in nd_input_set:
            vec_values.add(iname)
            if in_dtypes_by_name[iname] == "bool":
                bool_vec_values.add(iname)
                zero_one_vec_values.add(iname)
        elif iname in context.tensors and context.tensors[iname].ndim == 0:
            s_sym = fresh_sym(f"nt_vs_{iname}")
            scalar_decls.append(f"float {s_sym} = nt_to_float({iname});")
            scalar_exprs[iname] = s_sym
        elif iname in context.shape_params:
            s_sym = fresh_sym(f"nt_vs_{iname}")
            scalar_decls.append(f"float {s_sym} = nt_to_float({iname});")
            scalar_exprs[iname] = s_sym

    for spec in context.kernel.tensors:
        if spec.name in vec_values or spec.name in scalar_exprs or spec.name in nd_output_set:
            continue
        if spec.ndim == 0 and spec.value is not None:
            lit = _c_f32_scalar_literal(spec.value)
            if lit is not None:
                s_sym = fresh_sym(f"nt_vs_{spec.name}")
                scalar_decls.append(f"float {s_sym} = {lit};")
                scalar_exprs[spec.name] = s_sym

    planned_steps: list[tuple[str, str, tuple[Any, ...]]] = []
    store_sources: dict[str, str] = {}
    cse_map: dict[tuple[Any, ...], str] = {}

    def is_num(name: str) -> bool:
        return name in scalar_exprs or name in vec_values

    def ensure_bool_f32_vec(name: str) -> bool:
        if name in bool_vec_values or name in zero_one_vec_values:
            bool_vec_values.add(name)
            return True
        if name in cmp_producers:
            bool_vec_values.add(name)
            zero_one_vec_values.add(name)
            vec_values.add(name)
            planned_steps.append(("cmp_to_bool_f32", name, cmp_producers[name]))
            return True
        return False

    def ensure_num_or_bool_f32(name: str) -> bool:
        if is_num(name):
            return True
        if name in bool_consts:
            scalar_exprs[name] = "1.0f" if bool_consts[name] else "0.0f"
            return True
        return ensure_bool_f32_vec(name)

    def check_float_res(op: ssa.Operation) -> bool:
        if not op.results:
            return False
        dt = op.results[0].type.dtype
        return dt is None or _normalize_dtype(dt) in {"float32", "float16"}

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
            out_target = op.operands[1]
            src_opnd = op.operands[0]
            if out_dtypes_by_name[out_target] == "bool":
                if src_opnd not in bool_consts and not ensure_bool_f32_vec(src_opnd):
                    return None
            elif not is_num(src_opnd):
                return None
            store_sources[out_target] = src_opnd
            continue

        if len(op.results) != 1:
            return None
        res = op.results[0].name

        res_dt_key = op.results[0].type.dtype
        cse_key = (
            code,
            tuple(op.operands),
            tuple(sorted((op.attrs or {}).items())),
            str(res_dt_key),
        )
        prev_res = cse_map.get(cse_key)
        if prev_res is not None:
            if prev_res in scalar_exprs:
                scalar_exprs[res] = scalar_exprs[prev_res]
            elif prev_res in bool_consts:
                bool_consts[res] = bool_consts[prev_res]
            elif prev_res in cmp_producers and prev_res not in bool_vec_values:
                cmp_producers[res] = cmp_producers[prev_res]
            else:
                if prev_res in vec_values:
                    vec_values.add(res)
                if prev_res in bool_vec_values:
                    bool_vec_values.add(res)
                if prev_res in zero_one_vec_values:
                    zero_one_vec_values.add(res)
                planned_steps.append(("alias", res, (prev_res,)))
            continue

        if code == "arith.constant":
            val = op.attrs.get("value")
            if isinstance(val, bool):
                bool_consts[res] = val
            else:
                lit = _c_f32_scalar_literal(val)
                if lit is None:
                    return None
                scalar_exprs[res] = lit
            cse_map[cse_key] = res
            continue

        if code == "tensor.zeros":
            if not check_float_res(op):
                raw_dt = op.results[0].type.dtype
                if raw_dt is not None and _normalize_dtype(raw_dt) not in {"int32", "int64"}:
                    return None
            scalar_exprs[res] = "0.0f"
            cse_map[cse_key] = res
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
            cse_map[cse_key] = res
            continue

        if code in {"tensor.cast", "arith.cast"}:
            if len(op.operands) not in {1, 2}:
                return None
            if len(op.operands) == 2 and op.operands[1] not in dtype_consts:
                return None
            raw_dt = op.attrs.get("dtype") or op.results[0].type.dtype
            if raw_dt is None:
                return None
            dt = _normalize_dtype(raw_dt)
            src = op.operands[0]
            if dt == "bool":
                if src in bool_consts:
                    bool_consts[res] = bool_consts[src]
                elif ensure_bool_f32_vec(src):
                    bool_vec_values.add(res)
                    zero_one_vec_values.add(res)
                    vec_values.add(res)
                    planned_steps.append(("alias", res, (src,)))
                elif src in scalar_exprs:
                    bool_consts[res] = False if scalar_exprs[src] in {"0.0f", "-0.0f"} else True
                elif src in vec_values:
                    z_sym = fresh_sym("nt_vz")
                    scalar_exprs[z_sym] = "0.0f"
                    cmp_producers[res] = ("CMPMODE::NE", src, z_sym)
                else:
                    return None
                cse_map[cse_key] = res
                continue
            if dt not in {"float32", "float16"}:
                return None
            if not ensure_num_or_bool_f32(src):
                return None
            if src in scalar_exprs:
                if dt == "float16":
                    s_sym = fresh_sym("nt_vs_c")
                    scalar_decls.append(f"float {s_sym} = (float)((half)({scalar_exprs[src]}));")
                    scalar_exprs[res] = s_sym
                else:
                    scalar_exprs[res] = scalar_exprs[src]
            else:
                vec_values.add(res)
                planned_steps.append(("cast_f16" if dt == "float16" else "alias", res, (src,)))
            cse_map[cse_key] = res
            continue

        if code in _CMP_MODES:
            if len(op.operands) != 2:
                return None
            lhs, rhs = op.operands
            if any(
                context.value_types.get(o, ssa.Type(kind="scalar")).kind == "dtype"
                for o in (lhs, rhs)
            ):
                return None
            if not (ensure_num_or_bool_f32(lhs) and ensure_num_or_bool_f32(rhs)):
                return None
            cmp_producers[res] = (_CMP_MODES[code], lhs, rhs)
            cse_map[cse_key] = res
            continue

        if code in _BOOL_BIN_OPS:
            if len(op.operands) != 2:
                return None
            b0, b1 = op.operands
            if not (ensure_bool_f32_vec(b0) and ensure_bool_f32_vec(b1)):
                return None
            bool_vec_values.add(res)
            zero_one_vec_values.add(res)
            vec_values.add(res)
            if code in _BOOL_AND_OPS:
                bop = "bool_and"
            elif code in _BOOL_OR_OPS:
                bop = "bool_or"
            else:
                bop = "bool_xor"
            planned_steps.append((bop, res, (b0, b1)))
            cse_map[cse_key] = res
            continue

        if code in _BOOL_NOT_OPS:
            if len(op.operands) != 1:
                return None
            b0 = op.operands[0]
            if not ensure_bool_f32_vec(b0):
                return None
            bool_vec_values.add(res)
            zero_one_vec_values.add(res)
            vec_values.add(res)
            planned_steps.append(("bool_not", res, (b0,)))
            cse_map[cse_key] = res
            continue

        if code == "select.where" or (code in {"call.where", "math.where"} and len(op.operands) == 3):
            if len(op.operands) != 3 or not check_float_res(op):
                return None
            cond, yes, no = op.operands
            if not (is_num(yes) and is_num(no)):
                return None
            if cond in bool_consts:
                chosen = yes if bool_consts[cond] else no
                if chosen in scalar_exprs:
                    scalar_exprs[res] = scalar_exprs[chosen]
                else:
                    vec_values.add(res)
                    planned_steps.append(("alias", res, (chosen,)))
                cse_map[cse_key] = res
                continue

            special = _match_special_where(cond, yes, no, op_map)
            if special is not None and special[1] in vec_values:
                vec_values.add(res)
                planned_steps.append((special[0], res, (special[1],)))
                cse_map[cse_key] = res
                continue

            if cond in cmp_producers and cond not in bool_vec_values:
                vec_values.add(res)
                planned_steps.append(("where_cmp", res, (*cmp_producers[cond], yes, no)))
                cse_map[cse_key] = res
                continue

            if cond in bool_vec_values or cond in zero_one_vec_values:
                vec_values.add(res)
                planned_steps.append(("where_bool_f32", res, (cond, yes, no)))
                cse_map[cse_key] = res
                continue

            return None

        if code == "arith.neg":
            if len(op.operands) != 1 or not check_float_res(op) or not is_num(op.operands[0]):
                return None
            src = op.operands[0]
            if src in scalar_exprs:
                s_sym = fresh_sym("nt_vs_n")
                scalar_decls.append(f"float {s_sym} = -({scalar_exprs[src]});")
                scalar_exprs[res] = s_sym
            else:
                vec_values.add(res)
                planned_steps.append(("neg", res, (src,)))
            cse_map[cse_key] = res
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
            if not (is_num(lhs) and is_num(rhs)):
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
            if lhs in scalar_exprs and rhs in scalar_exprs:
                if short in {"max", "min"}:
                    s_sym = fresh_sym("nt_vs_m")
                    scalar_decls.append(
                        f"float {s_sym} = {short}({scalar_exprs[lhs]}, {scalar_exprs[rhs]});"
                    )
                else:
                    op_c = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[short]
                    s_sym = fresh_sym("nt_vs_b")
                    scalar_decls.append(
                        f"float {s_sym} = ({scalar_exprs[lhs]}) {op_c} ({scalar_exprs[rhs]});"
                    )
                scalar_exprs[res] = s_sym
            else:
                vec_values.add(res)
                planned_steps.append((short, res, (lhs, rhs)))
            cse_map[cse_key] = res
            continue

        if code.startswith(("call.", "math.")):
            fn = code.split(".", 1)[1]
            if fn in {"isnan", "isfinite"}:
                raw_dt = op.results[0].type.dtype
                if raw_dt is not None and _normalize_dtype(raw_dt) not in {
                    "float32",
                    "float16",
                    "bool",
                    "int32",
                    "int64",
                }:
                    return None
            elif not check_float_res(op):
                return None

            if fn in {"max", "maximum", "min", "minimum"} and len(op.operands) == 2:
                lhs, rhs = op.operands
                if not (is_num(lhs) and is_num(rhs)):
                    return None
                short = "max" if fn in {"max", "maximum"} else "min"
                if lhs in scalar_exprs and rhs in scalar_exprs:
                    c_fn = "max" if short == "max" else "min"
                    s_sym = fresh_sym("nt_vs_m")
                    scalar_decls.append(
                        f"float {s_sym} = {c_fn}({scalar_exprs[lhs]}, {scalar_exprs[rhs]});"
                    )
                    scalar_exprs[res] = s_sym
                else:
                    vec_values.add(res)
                    planned_steps.append((short, res, (lhs, rhs)))
                cse_map[cse_key] = res
                continue

            if fn in _VEC_UNARY_MATH_FNS and len(op.operands) == 1:
                src = op.operands[0]
                if src in scalar_exprs:
                    c_expr = _render_scalar_unary_math_expr(fn, scalar_exprs[src])
                    if c_expr is None:
                        return None
                    s_sym = fresh_sym("nt_vs_u")
                    scalar_decls.append(f"float {s_sym} = {c_expr};")
                    scalar_exprs[res] = s_sym
                    cse_map[cse_key] = res
                    continue
                if src in vec_values:
                    vec_values.add(res)
                    if fn in {"isnan", "isfinite"}:
                        bool_vec_values.add(res)
                        zero_one_vec_values.add(res)
                    planned_steps.append((fn, res, (src,)))
                    cse_map[cse_key] = res
                    continue

        return None

    if set(store_sources.keys()) != nd_output_set:
        return None

    # Backward dead-step elimination (e.g. `-x` folded into `Abs(x)`)
    live_vals: set[str] = set(store_sources.values())
    pruned_rev: list[tuple[str, str, tuple[Any, ...]]] = []
    for kind, res, args in reversed(planned_steps):
        if res not in live_vals:
            continue
        pruned_rev.append((kind, res, args))
        for arg in args:
            if isinstance(arg, str):
                live_vals.add(arg)
    planned_steps = list(reversed(pruned_rev))

    # Compute reference counts across planned_steps + store_sources for UB slot reuse
    ref_counts: Counter[str] = Counter()
    for _kind, _res, args in planned_steps:
        for arg in args:
            if isinstance(arg, str) and (arg in vec_values or arg in bool_vec_values):
                ref_counts[arg] += 1
    for out_val in store_sources.values():
        if out_val in vec_values or out_val in bool_vec_values:
            ref_counts[out_val] += 1

    active_inputs = [n for n in nd_inputs if ref_counts[n] > 0]

    slot_of: dict[str, int] = {}
    free_slots: list[int] = []
    num_slots = 0

    def acquire_slot() -> int:
        nonlocal num_slots
        if free_slots:
            return free_slots.pop()
        idx = num_slots
        num_slots += 1
        return idx

    def release_use(val: str) -> None:
        if val not in slot_of:
            return
        ref_counts[val] -= 1
        if ref_counts[val] <= 0:
            s = slot_of.pop(val)
            if s not in slot_of.values():
                free_slots.append(s)

    for in_name in active_inputs:
        slot_of[in_name] = acquire_slot()

    scr0 = fresh_sym("nt_vscr0")
    scr1 = fresh_sym("nt_vscr1")
    scr2 = fresh_sym("nt_vscr2")
    vmask = fresh_sym("nt_vmask")
    vhalf = fresh_sym("nt_vhalf")
    vu8 = fresh_sym("nt_vu8")
    vi32 = fresh_sym("nt_vi32")
    vcur = fresh_sym("nt_vcur")
    valign = fresh_sym("nt_valign")
    voff = fresh_sym("nt_voff")

    slot_syms: list[str] = []

    def slot_sym(idx: int) -> str:
        while len(slot_syms) <= idx:
            slot_syms.append(fresh_sym(f"nt_vf{len(slot_syms)}"))
        return slot_syms[idx]

    has_bool_output = any(dt == "bool" for dt in out_dtypes_by_name.values())
    has_bool_input = any(in_dtypes_by_name[n] == "bool" for n in active_inputs)
    need_i32_in = any(in_dtypes_by_name[n] == "int32" for n in active_inputs)
    need_scr2 = False
    need_mask = False
    need_half = io_dtype == "float16" or has_bool_output or has_bool_input
    need_u8 = has_bool_output or has_bool_input
    body_ops: list[str] = []

    def materialize_vec(operand: str, scratch_sym: str) -> str:
        if operand in slot_of:
            return slot_sym(slot_of[operand])
        body_ops.append(f"Duplicate({scratch_sym}, {scalar_exprs[operand]}, {valign});")
        body_ops.append("PipeBarrier<PIPE_V>();")
        return scratch_sym

    for kind, res, args in planned_steps:
        if kind == "alias":
            src = args[0]
            slot_of[res] = slot_of[src]
            release_use(src)
            if ref_counts[res] <= 0:
                s = slot_of.pop(res, None)
                if s is not None and s not in slot_of.values():
                    free_slots.append(s)
            continue

        dst_idx = acquire_slot()
        dst = slot_sym(dst_idx)

        if kind == "cast_f16":
            need_half = True
            s0 = slot_sym(slot_of[args[0]])
            body_ops.extend(
                (
                    f"Cast({vhalf}, {s0}, RoundMode::CAST_RINT, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Cast({dst}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(args[0])
        elif kind in _VEC_UNARY_MATH_FNS or kind in {"relu", "neg"}:
            s0 = slot_sym(slot_of[args[0]])
            emitted = _emit_vec_unary_math(kind, dst, s0, valign, scr0, scr1, scr2, vmask)
            if emitted is None:
                return None
            u_lines, u_mask, u_scr2 = emitted
            if u_mask:
                need_mask = True
            if u_scr2:
                need_scr2 = True
            body_ops.extend(u_lines)
            release_use(args[0])
        elif kind in {"add", "mul", "max", "min"}:
            lhs, rhs = args
            vec_fn = {"add": "Add", "mul": "Mul", "max": "Max", "min": "Min"}[kind]
            sca_fn = {"add": "Adds", "mul": "Muls", "max": "Maxs", "min": "Mins"}[kind]
            if lhs in slot_of and rhs in slot_of:
                body_ops.extend(
                    (
                        f"{vec_fn}({dst}, {slot_sym(slot_of[lhs])}, {slot_sym(slot_of[rhs])}, {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            elif lhs in slot_of:
                body_ops.extend(
                    (
                        f"{sca_fn}({dst}, {slot_sym(slot_of[lhs])}, {scalar_exprs[rhs]}, {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            else:
                body_ops.extend(
                    (
                        f"{sca_fn}({dst}, {slot_sym(slot_of[rhs])}, {scalar_exprs[lhs]}, {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            release_use(lhs)
            release_use(rhs)
        elif kind == "sub":
            lhs, rhs = args
            if lhs in slot_of and rhs in slot_of:
                body_ops.extend(
                    (
                        f"Sub({dst}, {slot_sym(slot_of[lhs])}, {slot_sym(slot_of[rhs])}, {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            elif lhs in slot_of:
                body_ops.extend(
                    (
                        f"Adds({dst}, {slot_sym(slot_of[lhs])}, -({scalar_exprs[rhs]}), {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            else:
                body_ops.extend(
                    (
                        f"Muls({scr0}, {slot_sym(slot_of[rhs])}, -1.0f, {valign});",
                        "PipeBarrier<PIPE_V>();",
                        f"Adds({dst}, {scr0}, {scalar_exprs[lhs]}, {valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            release_use(lhs)
            release_use(rhs)
        elif kind == "div":
            lhs, rhs = args
            v_lhs = materialize_vec(lhs, scr0)
            v_rhs = materialize_vec(rhs, scr1)
            body_ops.extend((f"Div({dst}, {v_lhs}, {v_rhs}, {valign});", "PipeBarrier<PIPE_V>();"))
            release_use(lhs)
            release_use(rhs)
        elif kind == "cmp_to_bool_f32":
            need_mask = True
            cmp_mode, lhs, rhs = args
            v_lhs = materialize_vec(lhs, scr0)
            v_rhs = materialize_vec(rhs, scr1)
            hw_mode = "CMPMODE::EQ" if cmp_mode == "CMPMODE::NE" else cmp_mode
            t_lit = "0.0f" if cmp_mode == "CMPMODE::NE" else "1.0f"
            f_lit = "1.0f" if cmp_mode == "CMPMODE::NE" else "0.0f"
            body_ops.extend(
                (
                    f"Compare({vmask}, {v_lhs}, {v_rhs}, {hw_mode}, (uint32_t){valign});",
                    f"Duplicate({scr0}, {t_lit}, {valign});",
                    f"Duplicate({scr1}, {f_lit}, {valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Select({dst}, {vmask}, {scr0}, {scr1}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(lhs)
            release_use(rhs)
        elif kind in {"bool_and", "bool_or"}:
            b0, b1 = args
            fn_c = "Mul" if kind == "bool_and" else "Max"
            body_ops.extend(
                (
                    f"{fn_c}({dst}, {slot_sym(slot_of[b0])}, {slot_sym(slot_of[b1])}, {valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(b0)
            release_use(b1)
        elif kind == "bool_xor":
            b0, b1 = args
            body_ops.extend(
                (
                    f"Sub({scr0}, {slot_sym(slot_of[b0])}, {slot_sym(slot_of[b1])}, {valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Abs({dst}, {scr0}, {valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(b0)
            release_use(b1)
        elif kind == "bool_not":
            b0 = args[0]
            body_ops.extend(
                (
                    f"Muls({scr0}, {slot_sym(slot_of[b0])}, -1.0f, {valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Adds({dst}, {scr0}, 1.0f, {valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(b0)
        elif kind == "where_cmp":
            need_mask = True
            cmp_mode, lhs, rhs, yes, no = args
            v_lhs = materialize_vec(lhs, scr0)
            v_rhs = materialize_vec(rhs, scr1)
            hw_mode = "CMPMODE::EQ" if cmp_mode == "CMPMODE::NE" else cmp_mode
            body_ops.extend(
                (
                    f"Compare({vmask}, {v_lhs}, {v_rhs}, {hw_mode}, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            v_yes = materialize_vec(yes, scr0)
            v_no = materialize_vec(no, scr1)
            sel_a, sel_b = (v_no, v_yes) if cmp_mode == "CMPMODE::NE" else (v_yes, v_no)
            body_ops.extend(
                (
                    f"Select({dst}, {vmask}, {sel_a}, {sel_b}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(lhs)
            release_use(rhs)
            release_use(yes)
            release_use(no)
        elif kind == "where_bool_f32":
            need_mask = True
            cond, yes, no = args
            body_ops.extend(
                (
                    f"Duplicate({scr0}, 0.5f, {valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Compare({vmask}, {slot_sym(slot_of[cond])}, {scr0}, CMPMODE::GT, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            v_yes = materialize_vec(yes, scr0)
            v_no = materialize_vec(no, scr1)
            body_ops.extend(
                (
                    f"Select({dst}, {vmask}, {v_yes}, {v_no}, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            release_use(cond)
            release_use(yes)
            release_use(no)
        else:
            return None

        slot_of[res] = dst_idx
        if ref_counts[res] <= 0:
            s = slot_of.pop(res)
            if s not in slot_of.values():
                free_slots.append(s)

    # Ensure all outputs are in UB slots
    out_slot_off: dict[str, tuple[str, int]] = {}
    for out_name in nd_outputs:
        src_val = store_sources[out_name]
        if src_val in slot_of:
            s_idx = slot_of[src_val]
            out_slot_off[out_name] = (slot_sym(s_idx), s_idx * VEC_F32_SLOT_BYTES)
        else:
            s_idx = acquire_slot()
            s_sym_out = slot_sym(s_idx)
            dup_expr = (
                ("1.0f" if bool_consts[src_val] else "0.0f")
                if src_val in bool_consts
                else scalar_exprs[src_val]
            )
            body_ops.extend(
                (
                    f"Duplicate({s_sym_out}, {dup_expr}, {valign});",
                    "PipeBarrier<PIPE_V>();",
                )
            )
            out_slot_off[out_name] = (s_sym_out, s_idx * VEC_F32_SLOT_BYTES)

    # Compute UB offsets and verify strict 176 KiB budget
    ub_cursor = num_slots * VEC_F32_SLOT_BYTES
    scr0_off = ub_cursor
    ub_cursor += VEC_F32_SLOT_BYTES
    scr1_off = ub_cursor
    ub_cursor += VEC_F32_SLOT_BYTES
    scr2_off = ub_cursor
    if need_scr2:
        ub_cursor += VEC_F32_SLOT_BYTES
    i32_off = ub_cursor
    if need_i32_in:
        ub_cursor += VEC_F32_SLOT_BYTES
    mask_off = ub_cursor
    if need_mask:
        ub_cursor += VEC_MASK_SLOT_BYTES
    half_off = ub_cursor
    if need_half:
        ub_cursor += VEC_F16_SLOT_BYTES
    u8_off = ub_cursor
    if need_u8:
        ub_cursor += VEC_MASK_SLOT_BYTES

    if ub_cursor > VEC_UB_BUDGET_BYTES:
        return None

    # Build runtime contiguity + shape-equality condition
    vtot = fresh_sym("nt_vtot")
    vok = fresh_sym("nt_vok")
    vchunk = fresh_sym("nt_vchunk")
    vstart = fresh_sym("nt_vstart")
    vend = fresh_sym("nt_vend")

    tot_expr = c_integer_expr(" * ".join(f"((int64_t)({ax}))" for ax in ref_shape))
    cond_terms = [can_parallel_sym, f"({vtot} >= 1024)"]

    for name in (*nd_inputs, *nd_outputs):
        _nd, sh, st, _app = layout_facts[name]
        if name != ref_name:
            for ax, rax in zip(sh, ref_shape):
                if ax != rax:
                    cond_terms.append(f"(({ax}) == ({rax}))")
        if st and name in nd_input_set:
            for axis_i, stride_s in enumerate(st):
                trailing = " * ".join(f"((int64_t)({n}))" for n in sh[axis_i + 1 :]) or "1"
                cond_terms.append(f"(({sh[axis_i]}) == 1 || ({stride_s}) == ({trailing}))")

    ub_decls = [
        f"LocalTensor<float> {slot_sym(i)}(TPosition::VECCALC, {i * VEC_F32_SLOT_BYTES}u, {VEC_TILE_ELEMS});"
        for i in range(num_slots)
    ]
    ub_decls.append(f"LocalTensor<float> {scr0}(TPosition::VECCALC, {scr0_off}u, {VEC_TILE_ELEMS});")
    ub_decls.append(f"LocalTensor<float> {scr1}(TPosition::VECCALC, {scr1_off}u, {VEC_TILE_ELEMS});")
    if need_scr2:
        ub_decls.append(f"LocalTensor<float> {scr2}(TPosition::VECCALC, {scr2_off}u, {VEC_TILE_ELEMS});")
    if need_i32_in:
        ub_decls.append(f"LocalTensor<int32_t> {vi32}(TPosition::VECCALC, {i32_off}u, {VEC_TILE_ELEMS});")
    if need_mask:
        ub_decls.append(f"LocalTensor<uint8_t> {vmask}(TPosition::VECCALC, {mask_off}u, {VEC_TILE_ELEMS});")
    if need_half:
        ub_decls.append(f"LocalTensor<half> {vhalf}(TPosition::VECCALC, {half_off}u, {VEC_TILE_ELEMS});")
    if need_u8:
        ub_decls.append(f"LocalTensor<uint8_t> {vu8}(TPosition::VECCALC, {u8_off}u, {VEC_TILE_ELEMS});")

    elem_bytes = 4 if io_dtype == "float32" else 2
    if not need_i32_in and not has_bool_input:
        copy_in_lines = [
            f"DataCopyExtParams nt_vcp_in{{1, (uint32_t)({vcur} * {elem_bytes}), 0, 0, 0}};",
            "DataCopyPadExtParams<uint8_t> nt_vpad_in{false, 0, 0, 0};",
            "PipeBarrier<PIPE_ALL>();",
        ]
        for idx_in, in_name in enumerate(active_inputs):
            in_slot = idx_in
            g_sym = f"nt_vgin_{idx_in}"
            u_sym = f"nt_vuin_{idx_in}"
            if io_dtype == "float32":
                s_off = in_slot * VEC_F32_SLOT_BYTES
                copy_in_lines.extend(
                    (
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {s_off}u, {VEC_F32_SLOT_BYTES});",
                        f"DataCopyPad({u_sym}, {g_sym}, nt_vcp_in, nt_vpad_in);",
                    )
                )
            else:
                copy_in_lines.extend(
                    (
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {half_off}u, {VEC_F16_SLOT_BYTES});",
                        "PipeBarrier<PIPE_ALL>();",
                        f"DataCopyPad({u_sym}, {g_sym}, nt_vcp_in, nt_vpad_in);",
                        "PipeBarrier<PIPE_ALL>();",
                        f"Cast({slot_sym(in_slot)}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
        copy_in_lines.append("PipeBarrier<PIPE_ALL>();")
    else:
        copy_in_lines = [
            "DataCopyPadExtParams<uint8_t> nt_vpad_in{false, 0, 0, 0};",
            "PipeBarrier<PIPE_ALL>();",
        ]
        for idx_in, in_name in enumerate(active_inputs):
            in_slot = idx_in
            in_dt = in_dtypes_by_name[in_name]
            g_sym = f"nt_vgin_{idx_in}"
            u_sym = f"nt_vuin_{idx_in}"
            cp_sym = f"nt_vcp_in_{idx_in}"
            if in_dt == "float32":
                s_off = in_slot * VEC_F32_SLOT_BYTES
                copy_in_lines.extend(
                    (
                        f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 4), 0, 0, 0}};",
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {s_off}u, {VEC_F32_SLOT_BYTES});",
                        f"DataCopyPad({u_sym}, {g_sym}, {cp_sym}, nt_vpad_in);",
                    )
                )
            elif in_dt == "float16":
                copy_in_lines.extend(
                    (
                        f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 2), 0, 0, 0}};",
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {half_off}u, {VEC_F16_SLOT_BYTES});",
                        "PipeBarrier<PIPE_ALL>();",
                        f"DataCopyPad({u_sym}, {g_sym}, {cp_sym}, nt_vpad_in);",
                        "PipeBarrier<PIPE_ALL>();",
                        f"Cast({slot_sym(in_slot)}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            elif in_dt == "int32":
                copy_in_lines.extend(
                    (
                        f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 4), 0, 0, 0}};",
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {i32_off}u, {VEC_F32_SLOT_BYTES});",
                        "PipeBarrier<PIPE_ALL>();",
                        f"DataCopyPad({u_sym}, {g_sym}, {cp_sym}, nt_vpad_in);",
                        "PipeBarrier<PIPE_ALL>();",
                        f"Cast({slot_sym(in_slot)}, {vi32}, RoundMode::CAST_RINT, (uint32_t){valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
            else:  # bool (uint8_t) -> half -> float32
                copy_in_lines.extend(
                    (
                        f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 1), 0, 0, 0}};",
                        f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({in_name} + {voff}));",
                        "PipeBarrier<PIPE_ALL>();",
                        f"DataCopyPad({vu8}, {g_sym}, {cp_sym}, nt_vpad_in);",
                        "PipeBarrier<PIPE_ALL>();",
                        f"Cast({vhalf}, {vu8}, RoundMode::CAST_NONE, (uint32_t){valign});",
                        "PipeBarrier<PIPE_V>();",
                        f"Cast({slot_sym(in_slot)}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){valign});",
                        "PipeBarrier<PIPE_V>();",
                    )
                )
        copy_in_lines.append("PipeBarrier<PIPE_ALL>();")

    copy_out_lines: list[str] = ["PipeBarrier<PIPE_ALL>();"]
    for idx_out, out_name in enumerate(nd_outputs):
        out_s_sym, out_off = out_slot_off[out_name]
        out_dt = out_dtypes_by_name[out_name]
        g_sym = f"nt_vgout_{idx_out}"
        u_sym = f"nt_vuout_{idx_out}"
        cp_sym = f"nt_vcp_out_{idx_out}"
        if out_dt == "bool":
            copy_out_lines.extend(
                (
                    f"Cast({vhalf}, {out_s_sym}, RoundMode::CAST_NONE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_V>();",
                    f"Cast({vu8}, {vhalf}, RoundMode::CAST_NONE, (uint32_t){valign});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 1), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {voff}));",
                    f"DataCopyPad({g_sym}, {vu8}, {cp_sym});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )
        elif out_dt == "float32":
            copy_out_lines.extend(
                (
                    f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 4), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {voff}));",
                    f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {out_off}u, {VEC_F32_SLOT_BYTES});",
                    f"DataCopyPad({g_sym}, {u_sym}, {cp_sym});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )
        else:
            copy_out_lines.extend(
                (
                    f"Cast({vhalf}, {out_s_sym}, RoundMode::CAST_RINT, (uint32_t){valign});",
                    "PipeBarrier<PIPE_ALL>();",
                    f"DataCopyExtParams {cp_sym}{{1, (uint32_t)({vcur} * 2), 0, 0, 0}};",
                    f"GlobalTensor<uint8_t> {g_sym}; {g_sym}.SetGlobalBuffer((__gm__ uint8_t*)({out_name} + {voff}));",
                    f"LocalTensor<uint8_t> {u_sym}(TPosition::VECCALC, {half_off}u, {VEC_F16_SLOT_BYTES});",
                    f"DataCopyPad({g_sym}, {u_sym}, {cp_sym});",
                    "PipeBarrier<PIPE_ALL>();",
                )
            )

    loop_body = "\n".join(
        [
            f"int32_t {vcur} = (int32_t)(({vend} - {voff}) < {VEC_TILE_ELEMS} ? ({vend} - {voff}) : {VEC_TILE_ELEMS});",
            f"int32_t {valign} = (({vcur} + 63) / 64) * 64;",
            *copy_in_lines,
            *body_ops,
            *copy_out_lines,
        ]
    )

    vec_block = "\n".join(
        [
            f"int64_t {vtot} = ({can_parallel_sym}) ? ({tot_expr}) : 0;",
            f"bool {vok} = {' && '.join(cond_terms)};",
            f"if ({vok}) {{",
            *(f"    {ln}" for ln in scalar_decls),
            *(f"    {ln}" for ln in ub_decls),
            f"    int64_t {vchunk} = ((({vtot} + {block_step} - 1) / {block_step} + 63) / 64) * 64;",
            f"    int64_t {vstart} = {block_id} * {vchunk};",
            f"    int64_t {vend} = {vstart} + {vchunk};",
            f"    if ({vend} > {vtot}) {{ {vend} = {vtot}; }}",
            f"    for (int64_t {voff} = {vstart}; {voff} < {vend}; {voff} += {VEC_TILE_ELEMS}) {{",
            *(f"        {ln}" for ln in loop_body.splitlines()),
            "    }",
            "}",
        ]
    )

    return vec_block
