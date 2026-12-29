"""AscendC scalar lowering through the shared typed SSA emitter."""

import ast
import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.analysis import walk_ops as _walk_ops
from ninetoothed.backends.emitters.ascendc_math import render_math_support
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.c_types import (
    CScalarArithmeticMixin,
    render_c_type_support,
    render_int32_cast_support,
)
from ninetoothed.backends.emitters.expressions import c_integer_expr
from ninetoothed.backends.emitters.task_launch import allocate_private_symbol
from ninetoothed.ir import Kernel, ssa

_normalize_dtype = common.normalize_dtype


@dataclass(frozen=True, kw_only=True)
class AscendCTarget(CScalarArithmeticMixin, EmitterTarget):
    backend: Target = Target.ASCENDC
    language: str = "ascendc/c++"
    suffix: str = "ascendc"
    source_route: str = "ssa-unified-ascendc-emitter"
    c_style_syntax: bool = True

    def index_cast(self, value: str) -> str:
        return f"(int64_t)({value})"

    def assign_scalar(self, name: str, value: str, *, mutable: bool) -> str:
        del mutable

        return f"{name} = {value};"

    def literal(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"

        if value == "nan" or (isinstance(value, float) and math.isnan(value)):
            return f"{self.global_helper('nt_nan')}()"

        if isinstance(value, float) and math.isinf(value):
            function = self.global_helper("nt_inf")

            return f"{function}()" if value > 0 else f"-{function}()"

        if value == "inf":
            return f"{self.global_helper('nt_inf')}()"

        if value == "-inf":
            return f"-{self.global_helper('nt_inf')}()"

        if isinstance(value, float):
            # Ccec treats unsuffixed float literals as double, which is not
            # supported in aicore functions.
            return f"{value}f"

        if isinstance(value, int):
            if value == -(1 << 63):
                # A bare decimal 2^63 has unsigned type before unary minus.
                # In a masked term it would promote signed comparisons.
                return "(-9223372036854775807LL - 1LL)"

            return repr(value)

        return repr(value)

    def cast(self, dtype, value):
        normalized = _normalize_dtype(dtype)

        if normalized == "int32":
            return f"{self.global_helper('nt_cast_int32')}({value})"

        if normalized == "float16":
            return f"((half)(float)({value}))"

        if normalized == "bfloat16":
            return f"NtBFloat16((float)({value}))"

        if normalized in {"uint32", "uint64"}:
            return f"(({self.type_name(dtype)})(int64_t)({value}))"

        if normalized == "float32":
            return f"{self.global_helper('nt_to_float')}({value})"

        return f"(({self.type_name(dtype)})({value}))"

    def type_name(self, dtype, kind=None):
        return _ascendc_type(dtype, kind)

    def where(self, cond, yes, no):
        no = _ascendc_float_suffix(no)

        return f"nt_scalar_where({cond}, {yes}, {no})"

    def call(self, name, args):
        if name == "where":
            return self.where(args[0], args[1], args[2])

        if name == "load" and args:
            return f"nt_scalar_load({args[0]}, 0)"

        if name in {"block_dot", "dot"} and len(args) == 2:
            return f"(({args[0]}) * ({args[1]}))"

        if name == "rand" and len(args) >= 2:
            return f"{self.global_helper('ninetoothed_rand_uniform')}(({args[0]}), ({args[1]}))"

        if name == "sqrt" and len(args) == 1:
            return f"sqrt(({args[0]}))"

        function = _ASCENDC_CALL_FUNCS.get(name, name)

        if name in _ASCENDC_CALL_FUNCS and function.startswith("nt_"):
            function = self.global_helper(function)

        return f"{function}({', '.join(args)})"

    def program_id(self, axis=0):
        if axis != 0:
            raise ValueError("AscendC kernels use a one-dimensional block grid.")
        return "(int64_t)GetBlockIdx()"

    def loop_header(self, var, lower, upper, step):
        return f"for (int64_t {var} = {lower}; {var} < {upper}; {var} += {step}) {{"

    def reduce_update(self, operator, acc, term):
        if operator == "sum":
            return f"{acc} + {term}"

        function = "max" if operator == "max" else "min"

        return f"{function}({acc}, {term})"

    def reduce_update_typed(self, operator, acc, term, dtype):
        if dtype is None:
            return super().reduce_update_typed(operator, acc, term, dtype)

        term = self.cast(dtype, term)

        return _ascendc_reduction_update(
            operator,
            acc,
            term,
            target=self,
        )

    def reduction_compute_type(self, result_type):
        if result_type.dtype in {"float16", "bfloat16"}:
            return replace(result_type, dtype="float32")
        return result_type

    def reduction_result(self, value, result_type):
        if result_type.dtype in {"float16", "bfloat16"}:
            return self.cast(result_type.dtype, value)
        return value

    def arithmetic_result_type(self, operation, context) -> ssa.Type:
        if operation.opcode in {"call.isnan", "call.isfinite"}:
            return replace(operation.results[0].type, dtype="bool")
        return operation.results[0].type

    def check_numeric_result(self, operation, value, context):
        if operation.opcode == "select.where" and operation.results[0].type.dtype:
            return self.cast(operation.results[0].type.dtype, value)
        return super().check_numeric_result(operation, value, context)

    def store(self, tensor, index, value, *, mask=None):
        statement = f"nt_scalar_store({self.tensor_ref(tensor)}, {index}, {value});"

        return statement if mask is None else f"if ({mask}) {{\n    {statement}\n}}"

    def load(self, tensor, index, *, mask=None, other=0.0):
        return f"nt_scalar_load({self.tensor_ref(tensor)}, {index})"

    def schedule_context(self, context):
        from ninetoothed.backends.emitters.memory_guard import (
            dense_staging_memory_guard,
        )
        from ninetoothed.backends.emitters.scalar_tiles import plan_scalar_tiles

        arena = []
        arena_bytes = []

        def storage(slots):
            declarations, size = _ascendc_scalar_tile_storage(slots)
            arena.extend(declarations)
            arena_bytes.append(size)

            return ()

        try:
            plan = plan_scalar_tiles(
                context,
                self,
                storage=storage,
                budget=ASCENDC_TILE_ARENA_BUDGET,
                inline_elementwise=True,
                max_dynamic_extent=4096,
            )
        except ValueError as error:
            context.lowering_plans["scalar_tile_rejection"] = str(error)
            plan = None

        if plan is not None and context.kernel.ssa is not None:
            all_ssa_ops = tuple(
                op
                for block in context.kernel.ssa.blocks
                for op in _walk_ops(block.operations)
            )
            dot_cnt = sum(
                op.opcode in {"linalg.dot", "linalg.matmul"} for op in all_ssa_ops
            )
            red_cnt = sum(op.opcode.startswith("reduce.") for op in all_ssa_ops)
            static_tasks = _integer_literal_value(plan.tasks)

            if (
                dot_cnt == 1
                and red_cnt == 0
                and static_tasks is not None
                and static_tasks < 16
            ):
                context.lowering_plans["scalar_tile_rejection"] = (
                    "prefer-multicore-dot-fallback"
                )
                plan = None

        nonoverlap_guard = c_integer_expr(
            dense_staging_memory_guard(
                context, context.variables, context.outputs, dense_inputs=False
            )
        )
        context.lowering_plans["nonoverlap_guard"] = nonoverlap_guard

        if plan is not None and nonoverlap_guard != "false":
            effective_tile_guard = (
                f"({nonoverlap_guard}) && ({plan.guard})"
                if plan.guard
                else nonoverlap_guard
            )
            context.lowering_plans["scalar_tiles"] = (
                plan,
                effective_tile_guard,
                tuple(arena),
            )
            context.scheduled_metadata["ascendc_scalar_tile_storage"] = {
                "bytes": arena_bytes[0],
                "estimated_storage_bytes": plan.scratch_bytes,
                "logical_tasks": plan.tasks,
                "budget": ASCENDC_TILE_ARENA_BUDGET,
                "nonoverlap_guard": effective_tile_guard,
            }

        used_plan = context.lowering_plans.get("scalar_tiles")
        block_dim, block_source, dynamic_cap, dynamic_min = _ascendc_block_dim(
            context,
            plan=used_plan[0] if used_plan else None,
            nonoverlap_guard=nonoverlap_guard,
        )
        is_dynamic = dynamic_cap > 1
        context.scheduled_metadata["ascendc_execution"] = {
            "physical_blocks": dynamic_cap if is_dynamic else block_dim,
            "scalar_executor": (
                "block-zero/subblock-zero"
                if (block_dim <= 1 and not is_dynamic)
                else "block-strided/subblock-zero"
            ),
            "parallel_scalar_stores": block_dim > 1 or is_dynamic,
            "block_dim": block_dim,
            "dynamic_block_dim": is_dynamic,
            "dynamic_block_cap": dynamic_cap if is_dynamic else 1,
            "dynamic_min_units": dynamic_min if is_dynamic else 0,
            "block_dim_source": block_source,
        }

        return context

    def render_module(self, context: ModuleRenderContext) -> str:
        body = c_integer_expr(context.body)
        total = c_integer_expr(context.total)
        names = (*context.variables, *context.outputs, *context.shape_params)
        gm = {}

        for name in (*context.variables, *context.outputs):
            if context.tensors[name].ndim:
                gm[name] = allocate_private_symbol(
                    f"nt_gm_{name}", body, *names, *gm.values()
                )

        half_storage = {}

        for name in names:
            info = context.tensors.get(name)

            if (
                info is not None
                and info.ndim == 0
                and _normalize_dtype(info.dtype) == "float16"
            ):
                half_storage[name] = allocate_private_symbol(
                    f"nt_half_bits_{name}",
                    body,
                    *names,
                    *gm.values(),
                    *half_storage.values(),
                )

        parameters = [
            f"GM_ADDR {gm[name]}"
            if name in gm
            else _auxiliary_param(name, context.tensors)
            for name in names
        ]
        host_parameters = [
            _auxiliary_param(name, context.tensors, half_storage) for name in names
        ]
        stream = allocate_private_symbol(
            "nt_stream", body, *parameters, *host_parameters
        )
        host_parameters.append(f"aclrtStream {stream}")

        if half_storage:
            context.scheduled_metadata["ascendc_host_scalar_abi"] = {
                "version": "uint16-half-v1",
                "half_storage_bindings": tuple(half_storage),
            }

        decode = "\n".join(
            f"    half {name};\n    ::memcpy(&{name}, &{bits}, sizeof({name}));"
            for name, bits in half_storage.items()
        )
        casts = "\n".join(
            f"    __gm__ {self.type_name(context.tensors[name].dtype)}* {name} = (__gm__ {self.type_name(context.tensors[name].dtype)}*){pointer};"
            for name, pointer in gm.items()
        )
        block_dim = _ascendc_selected_block_dim(context)
        exec_meta = context.scheduled_metadata.get("ascendc_execution") or {}
        is_dynamic = bool(exec_meta.get("dynamic_block_dim"))
        dynamic_cap = int(exec_meta.get("dynamic_block_cap", 1))
        dynamic_min = int(exec_meta.get("dynamic_min_units", MIN_ELEMENT_UNITS_PER_ASCENDC_BLOCK))
        nonoverlap_guard = context.lowering_plans.get("nonoverlap_guard", "false")
        selected = context.lowering_plans.get("scalar_tiles")
        multi_block = block_dim > 1 or is_dynamic

        if multi_block:
            block_id = allocate_private_symbol("nt_ascendc_block_id", body, *names)
            block_num = allocate_private_symbol("nt_ascendc_block_num", body, *names)
            lower = block_id
            step = block_num
            preamble = f"""    int64_t {block_id} = (int64_t)GetBlockIdx();
    int64_t {block_num} = (int64_t)GetBlockNum();
    if ({block_num} < 1) {{ {block_num} = 1; }}
"""
            block_guard = "// block-partitioned execution"
        else:
            block_id = "0"
            lower = "0"
            step = "1"
            preamble = ""
            block_guard = "if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) { return; }"

        serial_fallback = (
            f"for (int64_t {self.index_name}=0; {self.index_name}<({total}); "
            f"{self.index_name} += 1) {{\n{common.indent_block(body, '    ')}\n}}"
        )

        if selected is not None:
            plan, guard, arena = selected
            logical = allocate_private_symbol("nt_scalar_task", body, *names)
            tchunk = allocate_private_symbol("nt_tchunk", body, *names, logical)
            tstart = allocate_private_symbol("nt_tstart", body, *names, logical, tchunk)
            tend = allocate_private_symbol("nt_tend", body, *names, logical, tchunk, tstart)
            tiled = plan.body.replace("GetBlockIdx()", logical)
            else_clause = (
                f"}} else if ({block_id} == 0 && GetSubBlockIdx() == 0) {{\n"
                + common.indent_block(serial_fallback, "    ")
                + "\n}"
                if multi_block
                else "} else {\n" + common.indent_block(serial_fallback, "    ") + "\n}"
            )
            task_body = (
                f"if ({guard}) {{\n"
                + common.indent_block("\n".join(arena), "    ")
                + f"\n    int64_t {tchunk} = ((({plan.tasks}) + {step} - 1) / {step});"
                + f"\n    if ({tchunk} < 1) {{ {tchunk} = 1; }}"
                + f"\n    int64_t {tstart} = {lower} * {tchunk};"
                + f"\n    int64_t {tend} = {tstart} + {tchunk};"
                + f"\n    if ({tend} > ({plan.tasks})) {{ {tend} = ({plan.tasks}); }}"
                + f"\n    for (int64_t {logical}={tstart}; {logical}<{tend}; {logical} += 1) {{\n"
                + common.indent_block(tiled, "        ")
                + "\n    }\n"
                + else_clause
            )
        elif multi_block and nonoverlap_guard != "false":
            from ninetoothed.backends.emitters.ascendc_vector import (
                try_render_ascendc_vector_fast_path,
            )

            can_parallel = allocate_private_symbol("nt_can_parallel", body, *names)
            loop_lower = allocate_private_symbol("nt_loop_lower", body, *names)
            loop_step = allocate_private_symbol("nt_loop_step", body, *names)
            echunk = allocate_private_symbol("nt_echunk", body, *names)
            estart = allocate_private_symbol("nt_estart", body, *names)
            eend = allocate_private_symbol("nt_eend", body, *names)
            scalar_multi_body = (
                f"int64_t {echunk} = ((({total}) + {loop_step} - 1) / {loop_step});\n"
                f"if ({can_parallel} && ({total}) > 2048) {{ {echunk} = (({echunk} + 511) / 512) * 512; }}\n"
                f"else if ({can_parallel} && ({total}) > 16) {{ {echunk} = (({echunk} + 15) / 16) * 16; }}\n"
                f"if ({echunk} < 1) {{ {echunk} = 1; }}\n"
                f"int64_t {estart} = {loop_lower} * {echunk};\n"
                f"int64_t {eend} = {estart} + {echunk};\n"
                f"if ({eend} > ({total})) {{ {eend} = ({total}); }}\n"
                f"for (int64_t {self.index_name}={estart}; {self.index_name}<{eend}; "
                f"{self.index_name} += 1) {{\n{common.indent_block(body, '    ')}\n}}"
            )
            scalar_multi_body = _inject_ascendc_dma_line_caches(
                context,
                self,
                scalar_multi_body,
                nonoverlap_guard=can_parallel,
                reserved_names=(
                    *names,
                    *gm.values(),
                    stream,
                    block_id,
                    can_parallel,
                    loop_lower,
                    loop_step,
                    echunk,
                    estart,
                    eend,
                ),
            )
            vec_fast = try_render_ascendc_vector_fast_path(
                context,
                nonoverlap_guard=nonoverlap_guard,
                can_parallel_sym=can_parallel,
                block_id=loop_lower,
                block_step=loop_step,
                reserved_names=(
                    *names,
                    *gm.values(),
                    stream,
                    block_id,
                    can_parallel,
                    loop_lower,
                    loop_step,
                    echunk,
                    estart,
                    eend,
                ),
            )
            if vec_fast is not None:
                dispatch_body = (
                    f"{vec_fast} else {{\n"
                    f"{common.indent_block(scalar_multi_body, '    ')}\n"
                    "}"
                )
            else:
                dispatch_body = scalar_multi_body
            task_body = (
                f"bool {can_parallel} = ({nonoverlap_guard});\n"
                f"if (!{can_parallel} && ({block_id} != 0 || GetSubBlockIdx() != 0)) {{ return; }}\n"
                f"int64_t {loop_lower} = {can_parallel} ? {block_id} : 0;\n"
                f"int64_t {loop_step} = {can_parallel} ? {step} : 1;\n"
                f"{dispatch_body}"
            )
        else:
            task_body = serial_fallback

        if multi_block and nonoverlap_guard != "false":
            from ninetoothed.backends.emitters.ascendc_row_vector import (
                try_render_ascendc_row_reduction_fast_path,
            )

            rv_can_par = allocate_private_symbol("nt_rv_par", task_body, *names)
            rv_fast = try_render_ascendc_row_reduction_fast_path(
                context,
                nonoverlap_guard=nonoverlap_guard,
                can_parallel_sym=rv_can_par,
                block_id=lower,
                block_step=step,
                reserved_names=(
                    *names,
                    *gm.values(),
                    stream,
                    block_id,
                    rv_can_par,
                ),
            )
            if rv_fast is not None:
                task_body = (
                    f"bool {rv_can_par} = ({nonoverlap_guard});\n"
                    f"{rv_fast} else {{\n"
                    f"{common.indent_block(task_body, '    ')}\n"
                    "}"
                )

        raw_task_body = body + "\n" + task_body

        support = "\n\n".join(
            (
                _ascendc_support(context, raw_task_body),
                render_int32_cast_support("__aicore__ inline"),
                render_c_type_support(
                    raw_task_body,
                    "__aicore__ inline",
                    cast_conversions={"float": "nt_to_float(value)"},
                ),
            )
        )
        arguments = [
            f"(GM_ADDR)(uintptr_t){name}" if name in gm else name for name in names
        ]
        kernel_name = context.kernel.kernel_name

        if is_dynamic:
            units_expr = selected[0].tasks if selected is not None else total
            guard_expr = selected[1] if selected is not None else nonoverlap_guard
            units_sym = allocate_private_symbol("nt_work_units", body, *names, stream)
            raw_sym = allocate_private_symbol("nt_raw_blocks", body, *names, stream)
            dim_sym = allocate_private_symbol("nt_launch_blocks", body, *names, stream)
            host_launch_prep = (
                f"    int64_t {units_sym} = ({guard_expr}) ? (int64_t)({units_expr}) : 1;\n"
                f"    int64_t {raw_sym} = {units_sym} > 0 ? ({units_sym} / {dynamic_min}) : 1;\n"
                f"    uint32_t {dim_sym} = {raw_sym} <= 1 ? 1u : "
                f"({raw_sym} > {dynamic_cap} ? {dynamic_cap}u : (uint32_t){raw_sym});\n"
            )
            launch_dim_expr = dim_sym
        elif block_dim > 1 and nonoverlap_guard != "false":
            guard_expr = selected[1] if selected is not None else nonoverlap_guard
            dim_sym = allocate_private_symbol("nt_launch_blocks", body, *names, stream)
            host_launch_prep = (
                f"    uint32_t {dim_sym} = ({guard_expr}) ? {block_dim}u : 1u;\n"
            )
            launch_dim_expr = dim_sym
        else:
            host_launch_prep = ""
            launch_dim_expr = str(block_dim)

        return f"""// Generated by NineToothed's AscendC SSA backend.
#include "kernel_operator.h"
#include "acl/acl.h"
#include <type_traits>
#include <limits>
#include <string.h>
using namespace AscendC;
{support}
extern "C" __global__ __aicore__ void {kernel_name}_kernel(
{_render_signature_params(parameters)}
) {{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_CUBE__
    return;
#endif
    {block_guard}
{preamble}{casts}
{common.indent_block(task_body, "    ")}
}}
extern "C" int launch_{kernel_name}(
{_render_signature_params(host_parameters)}
) {{
{decode}
{host_launch_prep}    {kernel_name}_kernel<<<{launch_dim_expr}, nullptr, {stream}>>>({", ".join(arguments)});
    return 0;
}}
"""


def _ascendc_float_suffix(value: str) -> str:
    """Add the float suffix to bare decimal literals for aicore.

    ccec treats unsuffixed decimal literals as double, which is not
    supported in aicore functions.
    """
    stripped = value.strip()

    if re.fullmatch(r"-?\d+\.\d+", stripped):
        return f"{stripped}f"

    return value


def _ascendc_reduction_update(operator: str, lhs: str, rhs: str, *, target) -> str:
    if operator == "sum":
        return f"({lhs}) + ({rhs})"

    # Computed dtypes are C++ type text, so Python string tests cannot decide
    # floating versus integral. Explicitly keep the accumulator's value type
    # while the shared template propagates either NaN through the reduction.
    value_dtype = f"std::remove_cv<std::remove_reference<decltype({lhs})>::type>::type"

    function = f"_nt_reduce_{operator}"

    function = target.global_helper(function)

    return f"{function}<{value_dtype}>({lhs}, {rhs})"


def _ascendc_scalar_tile_storage(slots):
    offsets = []
    size = 0

    for dtype, count, name, width in slots:
        size = (size + 31) // 32 * 32
        offsets.append((dtype, name, size))
        size += count * width

    size = (size + 31) // 32 * 32

    if size > ASCENDC_TILE_ARENA_BUDGET:
        raise ValueError("Aligned scalar tile storage exceeds the UB budget.")
    return [
        "TPipe nt_tile_pipe;",
        "TBuf<QuePosition::VECCALC> nt_tile_arena;",
        f"nt_tile_pipe.InitBuffer(nt_tile_arena, {size});",
        "auto nt_tile_storage = nt_tile_arena.Get<uint8_t>();",
        "__ubuf__ uint8_t *nt_tile_base = (__ubuf__ uint8_t *)nt_tile_storage.GetPhyAddr();",
        *(
            f"__ubuf__ {dtype} *{name} = (__ubuf__ {dtype} *)(nt_tile_base + {offset});"
            for dtype, name, offset in offsets
        ),
    ], size


_ASCENDC_CALL_FUNCS = {
    "abs": "nt_fabs",
    "acos": "nt_acos",
    "asin": "nt_asin",
    "atan": "nt_atan",
    "atan2": "nt_atan2",
    "ceil": "nt_ceil",
    "copysign": "nt_copysign",
    "fmod": "nt_fmod",
    "isfinite": "nt_isfinite",
    "isnan": "nt_isnan",
    "nearbyint": "nt_nearbyint",
    "cos": "nt_cos",
    "cosh": "nt_cosh",
    "erf": "nt_erf",
    "exp": "nt_exp",
    "exp2": "nt_exp2",
    "expm1": "nt_expm1",
    "floor": "nt_floor",
    "log": "nt_log",
    "log1p": "nt_log1p",
    "log2": "nt_log2",
    "log10": "nt_log10",
    "max": "max",
    "maximum": "max",
    "min": "min",
    "minimum": "min",
    "pow": "nt_pow",
    "rsqrt": "nt_rsqrt",
    "sigmoid": "nt_sigmoid",
    "sin": "nt_sin",
    "sinh": "nt_sinh",
    "tan": "nt_tan",
    "tanh": "nt_tanh",
}


# ---------------------------------------------------------------------------
# AscendC 块级并行（多核切分）
#
# 改前行为：launch 恒为 `<<<1, ...>>>`，kernel 内第一句是
# `if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) { return; }`，
# 于是整张张量只由 0 号 block 的 0 号 subblock 串行处理。
# 这里在满足**静态白名单前置条件**时，把工作域按 block 步进切分
# （第 k 块处理 id, id+n, id+2n, ...），其余情况逐字保持原发射（无损回退）。
# ---------------------------------------------------------------------------

DEFAULT_ASCENDC_BLOCK_DIM = 48
# 910B2(dav-c220) 为 24 AIC / 48 AIV，AIV_ONLY kernel 在 AIV 上执行，
# 故取物理 AIV 数作默认块数；多余块只会排队，且内核用 GetBlockNum() 自洽，
# 不会出现"块数不符→漏算"。可用 NINETOOTHED_ASCENDC_BLOCK_DIM 覆盖。
MIN_ELEMENT_UNITS_PER_ASCENDC_BLOCK = 256
MIN_TILE_UNITS_PER_ASCENDC_BLOCK = 1
ASCENDC_TILE_ARENA_BUDGET = 176 * 1024
ASCENDC_DMA_CACHE_UB_BASE = 176 * 1024
ASCENDC_DMA_CACHE_UB_LIMIT = 192 * 1024 - 256
ASCENDC_DMA_CACHE_MAX_SLOTS = 30


def _select_ascendc_dma_line_bytes(num_slots: int, *, has_dot: bool = False) -> int:
    if not has_dot:
        return 512

    available = ASCENDC_DMA_CACHE_UB_LIMIT - ASCENDC_DMA_CACHE_UB_BASE

    for line_bytes in (4096, 2048, 1024, 512):
        if num_slots * line_bytes <= available:
            return line_bytes

    return 512


def _ascendc_physical_span_expr(
    info, *, bound_syms: frozenset[str] | None = None
) -> str | None:
    if info is None or info.ndim == 0:
        return None

    attrs = info.attrs or {}

    if attrs.get("jagged_offsets_param") or attrs.get("jagged_dim") is not None:
        return None

    shape = tuple(
        map(str, attrs.get("source_shape") or info.source_shape or info.shape)
    )
    strides = tuple(map(str, info.source_strides or attrs.get("source_strides", ())))

    if not shape or attrs.get("source_ndim", len(shape)) != len(shape):
        return None

    def _bound(tok: str) -> bool:
        return tok.isdecimal() or not bound_syms or tok in bound_syms

    if any(not re.fullmatch(r"[A-Za-z_]\w*|\d+", axis) or not _bound(axis) for axis in shape):
        return None

    if strides:
        if len(strides) != len(shape):
            return None

        terms = [
            f"(((int64_t)({axis}) - 1) * (int64_t)({stride}))"
            for axis, stride in zip(shape, strides)
            if _bound(stride)
        ]

        return c_integer_expr("1 + " + " + ".join(terms)) if terms else "1"

    return c_integer_expr(" * ".join(f"((int64_t)({axis}))" for axis in shape))


def _inject_ascendc_dma_line_caches(
    context: ModuleRenderContext,
    target: AscendCTarget,
    task_body: str,
    *,
    nonoverlap_guard: str,
    reserved_names: tuple[str, ...],
) -> str:
    """Coalesce scalar GM DMA into adaptive 512B..4KiB UB read/write lines."""
    if nonoverlap_guard == "false":
        return task_body

    has_indexed_store = any(
        _is_unsafe_indexed_store(store, context) for store in context.stores
    )

    bound_syms = frozenset((*context.variables, *context.outputs, *context.shape_params))
    ro_candidates: list[tuple[str, Any, str, re.Pattern[str]]] = []

    for name in context.variables:
        if len(ro_candidates) >= ASCENDC_DMA_CACHE_MAX_SLOTS or name in context.outputs:
            continue

        info = context.tensors.get(name)
        span_expr = _ascendc_physical_span_expr(info, bound_syms=bound_syms)

        if span_expr is None:
            continue

        pattern = re.compile(rf"\bnt_scalar_load\(\s*{re.escape(name)}\s*,")

        if pattern.search(task_body):
            ro_candidates.append((name, info, span_expr, pattern))

    wo_candidates: list[tuple[str, Any, str, re.Pattern[str]]] = []

    if not has_indexed_store:
        for name in context.outputs:
            if (
                len(ro_candidates) + len(wo_candidates) >= ASCENDC_DMA_CACHE_MAX_SLOTS
                or name in context.variables
            ):
                continue

            info = context.tensors.get(name)
            span_expr = _ascendc_physical_span_expr(info, bound_syms=bound_syms)

            if span_expr is None:
                continue

            pattern = re.compile(rf"\bnt_scalar_store\(\s*{re.escape(name)}\s*,")

            if pattern.search(task_body):
                wo_candidates.append((name, info, span_expr, pattern))

    total_slots = len(ro_candidates) + len(wo_candidates)

    if total_slots == 0:
        return task_body

    has_dot = context.kernel.ssa is not None and any(
        op.opcode in {"linalg.dot", "linalg.matmul"}
        for blk in context.kernel.ssa.blocks
        for op in _walk_ops(blk.operations)
    )
    line_bytes = _select_ascendc_dma_line_bytes(total_slots, has_dot=has_dot)
    used_syms = list(reserved_names)
    slot_idx = 0
    init_lines: list[str] = []
    flush_lines: list[str] = []
    rewritten = task_body
    guard_sym = allocate_private_symbol("nt_dma_safe", rewritten, *used_syms)
    used_syms.append(guard_sym)

    for name, info, span_expr, pattern in ro_candidates:
        ub_off = ASCENDC_DMA_CACHE_UB_BASE + slot_idx * line_bytes
        slot_idx += 1
        rc_sym = allocate_private_symbol(f"nt_rc_{name}", rewritten, *used_syms)
        used_syms.append(rc_sym)
        norm_dt = _normalize_dtype(info.dtype)

        if norm_dt == "bfloat16":
            init_lines.append(
                f"NtReadCache<uint16_t, {ub_off}u, {line_bytes}u> {rc_sym}; "
                f"{rc_sym}.init((const __gm__ uint16_t *){name}, {guard_sym} ? ({span_expr}) : 0);"
            )
            rewritten = pattern.sub(f"nt_rc_bfloat16_load({rc_sym},", rewritten)
        else:
            c_dt = target.type_name(info.dtype)
            init_lines.append(
                f"NtReadCache<{c_dt}, {ub_off}u, {line_bytes}u> {rc_sym}; "
                f"{rc_sym}.init({name}, {guard_sym} ? ({span_expr}) : 0);"
            )
            rewritten = pattern.sub(f"{rc_sym}.load(", rewritten)

    for name, info, _span_expr, pattern in wo_candidates:
        ub_off = ASCENDC_DMA_CACHE_UB_BASE + slot_idx * line_bytes
        slot_idx += 1
        wc_sym = allocate_private_symbol(f"nt_wc_{name}", rewritten, *used_syms)
        used_syms.append(wc_sym)
        norm_dt = _normalize_dtype(info.dtype)

        if norm_dt == "bfloat16":
            init_lines.append(
                f"NtWriteCombine<uint16_t, {ub_off}u, {line_bytes}u> {wc_sym}; "
                f"{wc_sym}.init((__gm__ uint16_t *){name}, {guard_sym});"
            )
            rewritten = pattern.sub(f"nt_wc_bfloat16_store({wc_sym},", rewritten)
        else:
            c_dt = target.type_name(info.dtype)
            init_lines.append(
                f"NtWriteCombine<{c_dt}, {ub_off}u, {line_bytes}u> {wc_sym}; "
                f"{wc_sym}.init({name}, {guard_sym});"
            )
            rewritten = pattern.sub(f"nt_wc_scalar_store({wc_sym},", rewritten)

        flush_lines.append(f"{wc_sym}.flush();")

    parts = [f"bool {guard_sym} = ({nonoverlap_guard});", *init_lines, rewritten, *flush_lines]

    return "\n".join(parts)


def _eval_integer_node(node) -> int | None:
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, int) and not isinstance(node.value, bool) else None

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _eval_integer_node(node.operand)

        return None if value is None else -value

    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod)
    ):
        left = _eval_integer_node(node.left)
        right = _eval_integer_node(node.right)

        if left is None or right is None:
            return None

        if isinstance(node.op, ast.Add):
            return left + right

        if isinstance(node.op, ast.Sub):
            return left - right

        if isinstance(node.op, ast.Mult):
            return left * right

        if right == 0:
            return None

        if isinstance(node.op, ast.Mod):
            return left % right

        return left // right

    return None


def _integer_literal_value(expression) -> int | None:
    """仅当表达式是纯整数算式时给出其值；含符号/变量则 None（→ 无损回退）。"""
    try:
        node = ast.parse(str(expression), mode="eval").body
    except (SyntaxError, ValueError):
        return None

    return _eval_integer_node(node)


def _eval_env_integer_node(node, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Name):
        return env.get(node.id)

    if isinstance(node, ast.Constant):
        return (
            node.value
            if isinstance(node.value, int) and not isinstance(node.value, bool)
            else None
        )

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _eval_env_integer_node(node.operand, env)
        return None if value is None else -value

    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod)
    ):
        left = _eval_env_integer_node(node.left, env)
        right = _eval_env_integer_node(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            return None
        if isinstance(node.op, ast.Mod):
            return left % right
        return left // right

    return None


def _is_disjoint_tile_local_store(store, context) -> bool:
    """Prove an indexed `out[i]` store writes strictly within an outer_index-disjoint tile."""
    if (
        store.attrs.get("source")
        or store.attrs.get("target_shape")
        or len(store.operands) < 2
        or store.operands[1] not in context.outputs
    ):
        return False

    indices = tuple(store.attrs.get("indices") or ())
    if len(indices) != 1:
        return False

    program = getattr(context.kernel, "ssa", None)
    if program is None:
        return False

    inductions = {
        op.attrs.get("induction")
        for blk in program.blocks
        for op in _walk_ops(blk.operations)
        if op.opcode == "scf.for" and op.attrs.get("induction")
    }
    idx_sym = str(indices[0])
    idx_op = context.operations.get(idx_sym)
    is_const_idx = (
        idx_op is not None
        and idx_op.opcode == "arith.constant"
        and isinstance(idx_op.attrs.get("value"), int)
        and not isinstance(idx_op.attrs.get("value"), bool)
    )
    if idx_sym not in inductions and not is_const_idx:
        return False

    info = context.tensors.get(store.operands[1])
    if info is None:
        return False
    templates = (info.attrs or {}).get("access_templates", ())
    if len(templates) != 1:
        return False

    t_shape = tuple(map(str, templates[0].get("shape", ())))
    if len(t_shape) != 1 or not t_shape[0].isdecimal():
        return False
    tile_k = int(t_shape[0])
    if tile_k < 1 or tile_k > 4096:
        return False

    offsets = tuple(map(str, templates[0].get("offsets", ())))
    if not offsets:
        return False

    outer_nodes = []
    tile_axes_found = 0

    for off_s in offsets:
        try:
            tree = ast.parse(off_s, mode="eval").body
        except (SyntaxError, ValueError):
            return False

        names_in_tree = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if "value_0" not in names_in_tree:
            outer_nodes.append(tree)
            continue

        if not (isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add)):
            return False
        left_names = {n.id for n in ast.walk(tree.left) if isinstance(n, ast.Name)}
        right_names = {n.id for n in ast.walk(tree.right) if isinstance(n, ast.Name)}
        if "value_0" in left_names or right_names != {"value_0"}:
            return False

        vals = [_eval_env_integer_node(tree.right, {"value_0": v}) for v in range(tile_k)]
        if any(v is None for v in vals):
            return False

        if all(v == 0 for v in vals):
            outer_nodes.append(tree.left)
        elif vals == list(range(tile_k)):
            if not (
                isinstance(tree.left, ast.BinOp)
                and isinstance(tree.left.op, ast.Mult)
                and _eval_integer_node(tree.left.right) == tile_k
            ):
                return False
            tile_axes_found += 1
            outer_nodes.append(tree.left.left)
        else:
            return False

    if tile_axes_found != 1:
        return False

    all_syms = sorted(
        {
            n.id
            for node in outer_nodes
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and n.id != "outer_index"
        }
    )
    probe_env = {sym: 513 + 64 * idx for idx, sym in enumerate(all_syms)}
    seen_coords = set()
    for probe_outer in range(64):
        env = dict(probe_env)
        env["outer_index"] = probe_outer
        coord = tuple(_eval_env_integer_node(node, env) for node in outer_nodes)
        if any(c is None for c in coord) or coord in seen_coords:
            return False
        seen_coords.add(coord)

    return True


def _is_unsafe_indexed_store(store, context) -> bool:
    if store.attrs.get("source") or (
        len(store.operands) >= 2 and store.operands[1] not in context.outputs
    ):
        return True
    if store.attrs.get("indices"):
        return not _is_disjoint_tile_local_store(store, context)
    return False


def _ascendc_parallel_rejection_reason(
    context, *, allow_reductions: bool = False
) -> str | None:
    """静态白名单：无原子、无间接散写、非协作归约才允许块级并行。"""
    program = getattr(context.kernel, "ssa", None)

    if program is None:
        return "missing-ssa"

    opcodes = {
        operation.opcode
        for block in program.blocks
        for operation in _walk_ops(block.operations)
    }

    if not allow_reductions and any(
        opcode.startswith("reduce.") for opcode in opcodes
    ):
        return "reduction-ops"

    if any(opcode.startswith("mem.atomic") for opcode in opcodes):
        return "atomic-ops"

    if any(_is_unsafe_indexed_store(store, context) for store in context.stores):
        return "indexed-store"

    if getattr(context, "cooperative_reduction_program", False):
        return "cooperative-reduction"

    return None


def _ascendc_block_dim_limit(context) -> tuple[int, str]:
    override = os.environ.get("NINETOOTHED_ASCENDC_BLOCK_DIM")

    if override:
        try:
            value = int(override)
        except ValueError:
            return DEFAULT_ASCENDC_BLOCK_DIM, "default"

        if value >= 1:
            return value, "env"

    return DEFAULT_ASCENDC_BLOCK_DIM, "default"


def _ascendc_block_dim(
    context, *, plan, nonoverlap_guard: str = "false"
) -> tuple[int, str, int, int]:
    # 有 nonoverlap_guard 时，不同 index 各自独立计算局部归约并写入互不重叠的输出元素；
    # 若运行时检测到输入/输出别名重叠，launch 自动退回 1 块且仅由 0 号块顺序执行。
    reason = _ascendc_parallel_rejection_reason(
        context, allow_reductions=(plan is not None or nonoverlap_guard != "false")
    )

    if reason is not None:
        return 1, f"rejected:{reason}", 1, 0

    if nonoverlap_guard == "false":
        return 1, "rejected:unguarded-overlap", 1, 0

    has_dot = any(
        operation.opcode in {"linalg.dot", "linalg.matmul"}
        for block in context.kernel.ssa.blocks
        for operation in _walk_ops(block.operations)
    )
    has_per_index_reduction = plan is None and any(
        operation.opcode.startswith("reduce.")
        or operation.opcode in {"linalg.dot", "linalg.matmul", "scf.for"}
        for block in context.kernel.ssa.blocks
        for operation in _walk_ops(block.operations)
    )

    if plan is not None:
        units = _integer_literal_value(plan.tasks)
        minimum = MIN_TILE_UNITS_PER_ASCENDC_BLOCK
    elif has_per_index_reduction:
        units = _integer_literal_value(context.total)
        minimum = 16
    else:
        units = _integer_literal_value(context.total)
        minimum = MIN_ELEMENT_UNITS_PER_ASCENDC_BLOCK

    cap, source = _ascendc_block_dim_limit(context)

    if units is None:
        if cap <= 1:
            return 1, f"static-cap:{source}", 1, 0

        dyn_min = 64 if (plan is None and not has_per_index_reduction) else minimum
        return 1, f"dynamic:{source}:min={dyn_min}", cap, dyn_min

    if units <= 0:
        return 1, "unknown-work", 1, 0

    blocks = min(cap, max(1, units // minimum))

    if blocks <= 1:
        return 1, "work-too-small", 1, 0

    return blocks, f"heuristic:{source}:units={units}:min={minimum}", 1, 0


def _ascendc_selected_block_dim(context) -> int:
    metadata = context.scheduled_metadata.get("ascendc_execution") or {}
    value = metadata.get("block_dim", 1)

    return value if isinstance(value, int) and value >= 1 else 1


def _ascendc_validate_atomics(kernel: Kernel) -> None:
    """Reject updates without a validated cross-kernel atomic primitive.

    Serial scalar writes inside one launch do not establish atomicity with
    concurrently executing kernels on other streams.
    """
    program = kernel.ssa

    if program is None:
        return

    uses_atomics = any(
        operation.opcode == "mem.atomic_add"
        for block in program.blocks
        for operation in _walk_ops(block.operations)
    )

    if uses_atomics:
        raise ValueError(
            "The AscendC backend does not support atomic updates: a validated "
            "device atomic primitive is required for concurrent launches."
        )


def _ascendc_support(context: ModuleRenderContext, body: str) -> str:
    """Emit helper functions required by the kernel body."""
    operations = {id(operation): operation for operation in context.operations.values()}
    lines: list[str] = [
        """struct NtBFloat16 {
    uint16_t bits;
    NtBFloat16() = default;
    __aicore__ inline NtBFloat16(float value) {
        union { float f; int32_t i; } word;
        word.f = value;
        if ((word.i & 0x7fffffff) > 0x7f800000) { bits = (uint16_t)((word.i >> 16) | 64); }
        else { bits = (uint16_t)(((uint32_t)word.i + 0x7fffu + ((word.i >> 16) & 1)) >> 16); }
    }
    __aicore__ inline operator float() const {
        union { float f; int32_t i; } word;
        word.i = (int32_t)bits << 16;
        return word.f;
    }
};
// Reserve the last 128 bytes of UB for scalar DMA scratch. The tile arena
// is separately bounded at UB - 256 bytes; all GM accesses use DMA, not DCache.

template<class T> __aicore__ inline T nt_dma_load(const __gm__ T* base, int64_t index) {
 LocalTensor<uint8_t> scratch(TPosition::VECCALC, 192*1024-128, 32);
 GlobalTensor<uint8_t> gm; gm.SetGlobalBuffer((__gm__ uint8_t *)(base+index));
 DataCopyExtParams copy{1,(uint32_t)sizeof(T),0,0,0};
 DataCopyPadExtParams<uint8_t> pad{false,0,0,0};
 SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
 DataCopyPad(scratch,gm,copy,pad);
 SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
 return *((__ubuf__ T *)scratch.GetPhyAddr());
}
template<class T> __aicore__ inline void nt_dma_store(__gm__ T* base, int64_t index,T value) {
 LocalTensor<uint8_t> scratch(TPosition::VECCALC, 192*1024-128, 32);
 *((__ubuf__ T *)scratch.GetPhyAddr())=value;
 SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
 GlobalTensor<uint8_t> gm; gm.SetGlobalBuffer((__gm__ uint8_t *)(base+index));
 DataCopyExtParams copy{1,(uint32_t)sizeof(T),0,0,0};
 DataCopyPad(gm,scratch,copy);
 SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
}

template <class T> struct _nt_value_cast;
template <class T, uint32_t UB_OFF, uint32_t LINE_BYTES = 512>
struct NtReadCache {
    static constexpr int64_t LINE_ELEMS = (int64_t)(LINE_BYTES / sizeof(T));
    const __gm__ T* base;
    __ubuf__ const T* ub_ptr;
    int64_t limit;
    int64_t tag;
    int64_t count;
    __aicore__ inline void init(const __gm__ T* ptr, int64_t lim) {
        LocalTensor<uint8_t> line(TPosition::VECCALC, UB_OFF, LINE_BYTES);
        base = ptr;
        ub_ptr = (__ubuf__ const T *)line.GetPhyAddr();
        limit = lim;
        tag = -1;
        count = 0;
    }
    __aicore__ inline T load(int64_t index) {
        uint64_t rel = (uint64_t)(index - tag);
        if (rel < (uint64_t)count) {
            return ub_ptr[rel];
        }
        if (index < 0 || index >= limit) {
            return nt_dma_load(base, index);
        }
        int64_t start = index & ~(LINE_ELEMS - 1);
        int64_t n = limit - start;
        if (n > LINE_ELEMS) { n = LINE_ELEMS; }
        LocalTensor<uint8_t> line(TPosition::VECCALC, UB_OFF, LINE_BYTES);
        GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer((__gm__ uint8_t *)(base + start));
        DataCopyExtParams copy{1, (uint32_t)(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
        DataCopyPad(line, gm, copy, pad);
        SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
        asm volatile("" ::: "memory");
        tag = start;
        count = n;
        return ub_ptr[index - start];
    }
};
template <uint32_t UB_OFF, uint32_t LINE_BYTES>
__aicore__ inline NtBFloat16 nt_rc_bfloat16_load(NtReadCache<uint16_t, UB_OFF, LINE_BYTES>& rc, int64_t index) {
    NtBFloat16 result;
    result.bits = rc.load(index);
    return result;
}
template <class T, uint32_t UB_OFF, uint32_t LINE_BYTES = 512>
struct NtWriteCombine {
    static constexpr int64_t LINE_ELEMS = (int64_t)(LINE_BYTES / sizeof(T));
    __gm__ T* base;
    __ubuf__ T* ub_ptr;
    bool enabled;
    int64_t start;
    int64_t count;
    __aicore__ inline void init(__gm__ T* ptr, bool en) {
        LocalTensor<uint8_t> line(TPosition::VECCALC, UB_OFF, LINE_BYTES);
        base = ptr;
        ub_ptr = (__ubuf__ T *)line.GetPhyAddr();
        enabled = en;
        start = 0;
        count = 0;
    }
    __aicore__ inline void flush() {
        if (count <= 0) { return; }
        asm volatile("" ::: "memory");
        SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
        LocalTensor<uint8_t> line(TPosition::VECCALC, UB_OFF, LINE_BYTES);
        GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer((__gm__ uint8_t *)(base + start));
        DataCopyExtParams copy{1, (uint32_t)(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(gm, line, copy);
        SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
        count = 0;
    }
    __aicore__ inline void store(int64_t index, T value) {
        if (!enabled || index < 0) {
            flush();
            nt_dma_store(base, index, value);
            return;
        }
        if (count == 0) {
            start = index;
            ub_ptr[0] = value;
            count = 1;
            return;
        }
        if (index == start + count && count < LINE_ELEMS) {
            ub_ptr[count] = value;
            count += 1;
            if (count == LINE_ELEMS) { flush(); }
            return;
        }
        if (index >= start && index < start + count) {
            ub_ptr[index - start] = value;
            return;
        }
        flush();
        start = index;
        ub_ptr[0] = value;
        count = 1;
    }
};
template <class T, uint32_t UB_OFF, uint32_t LINE_BYTES, class V>
__aicore__ inline void nt_wc_scalar_store(NtWriteCombine<T, UB_OFF, LINE_BYTES>& wc, int64_t index, V value) {
    wc.store(index, _nt_value_cast<T>::apply(value));
}
template <uint32_t UB_OFF, uint32_t LINE_BYTES, class V>
__aicore__ inline void nt_wc_bfloat16_store(NtWriteCombine<uint16_t, UB_OFF, LINE_BYTES>& wc, int64_t index, V value) {
    NtBFloat16 result((float)value);
    wc.store(index, result.bits);
}
template <class T> __aicore__ inline T nt_scalar_load(const __gm__ T *base, int64_t index) {
    return nt_dma_load(base, index);
}
__aicore__ inline NtBFloat16 nt_scalar_load(const __gm__ NtBFloat16 *base, int64_t index) {
    NtBFloat16 result; result.bits = nt_dma_load((const __gm__ uint16_t *)base, index); return result;
}
template <class T, class V> __aicore__ inline void nt_scalar_store(__gm__ T *base, int64_t index, V value) {
    nt_dma_store(base, index, _nt_value_cast<T>::apply(value));
}
template <class V> __aicore__ inline void nt_scalar_store(__gm__ NtBFloat16 *base, int64_t index, V value) {
    NtBFloat16 result((float)value); nt_dma_store((__gm__ uint16_t *)base, index, result.bits);
}
template <class T> struct NtWhereValue {
    using type = typename std::conditional<std::is_same<T, NtBFloat16>::value
        || std::is_same<T, half>::value, float, T>::type;
};
template <class A, class B>
__aicore__ inline auto nt_scalar_where(bool condition, A yes, B no)
    -> typename std::common_type<typename NtWhereValue<A>::type, typename NtWhereValue<B>::type>::type {
    using R = typename std::common_type<typename NtWhereValue<A>::type, typename NtWhereValue<B>::type>::type;
    return condition ? static_cast<R>(yes) : static_cast<R>(no);
}

template <class T> __aicore__ inline float nt_to_float(T value) {
    return static_cast<float>(value);
}
__aicore__ inline float nt_to_float(bool value) { return value ? 1.0f : 0.0f; }
__aicore__ inline float nt_to_float(uint64_t value) {
    if (!value) { return 0.0f; }
    uint64_t leading = value;
    int exponent = 0;
    for (; leading > 1; leading >>= 1) { ++exponent; }
    uint64_t significand;
    if (exponent <= 23) { significand = value << (23 - exponent); }
    else {
        int shift = exponent - 23;
        significand = value >> shift;
        uint64_t rest = value - (significand << shift);
        uint64_t halfway = uint64_t(1) << (shift - 1);
        if (rest > halfway || (rest == halfway && (significand & 1))) {
            ++significand;
        }
        if (significand == (uint64_t(1) << 24)) {
            significand >>= 1;
            ++exponent;
        }
    }
    // CCEC scalar wide-integer casts may narrow through int32. Construct
    // FP32 bits after one ties-to-even rounding, including carry to 2^64.
    union { uint32_t bits; float value; } result;
    result.bits = ((uint32_t)(exponent + 127) << 23)
        | ((uint32_t)significand & 0x007fffffu);
    return result.value;
}
__aicore__ inline float nt_to_float(int64_t value) {
    uint64_t bits = (uint64_t)value;
    float magnitude = nt_to_float(value < 0 ? uint64_t(0) - bits : bits);
    return value < 0 ? -magnitude : magnitude;
}
__aicore__ inline float nt_to_float(uint32_t value) {
    return nt_to_float((uint64_t)value);
}"""
    ]

    lines.append(render_math_support(body))

    if any(operation.opcode == "math.rand" for operation in operations.values()):
        lines.append(
            """\
// 64-bit immediates cannot be loaded on the scalar path, so the generator
// is kept entirely in uint32 arithmetic.
__aicore__ inline float ninetoothed_rand_uniform(
    uint64_t seed, uint64_t offset
) {
    uint32_t z = (uint32_t)(seed) ^ ((uint32_t)(offset) * 0x9E3779B1u);
    z = z + 0x6D2B79F5u;
    z = (z ^ (z >> 15)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    // aicore disallows direct uint-to-float casts; the shift guarantees
    // the value fits in a positive int32 so the signed cast is exact.
    return (float)(int32_t)(z >> 8) * (1.0f / 16777216.0f);
}"""
        )

    return "\n\n".join(lines)


def _render_signature_params(params: list[str]) -> str:
    return ",\n".join(f"    {param}" for param in params)


def _auxiliary_param(name, tensors, half_storage=None) -> str:
    info = tensors.get(name)

    if info is not None and info.ndim == 0:
        if half_storage is not None and name in half_storage:
            return f"uint16_t {half_storage[name]}"
        return f"{_ascendc_type(info.dtype)} {name}"
    return f"int64_t {name}"


def _ascendc_type(dtype: str | None, kind: str | None = None) -> str:
    dtype = common.normalize_dtype(dtype)

    if kind == "pointer":
        return f"{_ascendc_type(dtype)}*"

    if kind == "index" or dtype in {"index", "int64"}:
        return "int64_t"

    types = {
        "float32": "float",
        "float16": "half",
        "bfloat16": "NtBFloat16",
        "int8": "int8_t",
        "uint8": "uint8_t",
        "int16": "int16_t",
        "uint16": "uint16_t",
        "int32": "int32_t",
        "uint32": "uint32_t",
        "uint64": "uint64_t",
        "bool": "bool",
    }

    if dtype == "float64":
        raise ValueError(
            "The AscendC backend does not support `float64` device arithmetic "
            "or conversions on the dav-c220 target."
        )

    if dtype in {"float8_e4m3fn", "float8_e5m2"}:
        raise ValueError(
            f"The AscendC backend does not support `{dtype}` in the scalar "
            "lowering yet."
        )

    if dtype not in types:
        raise ValueError(f"Unsupported AscendC SSA dtype: {dtype!r}.")
    return types[dtype]


TARGET = AscendCTarget()


def emit(kernel: Kernel):
    _ascendc_validate_atomics(kernel)

    return common.emit(kernel, TARGET)
