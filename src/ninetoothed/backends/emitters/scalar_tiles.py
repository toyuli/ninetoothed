"""Materialize bounded SSA tile values once per program and loop iteration.

This is a conservative execution strategy for native scalar targets. It uses
the common SSA expression/index walker, preserves typed storage boundaries and
simultaneous region yields, and reuses scratch slots by SSA last use.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from math import prod

from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.analysis import operation_value_references, walk_ops
from ninetoothed.backends.emitters.context import EmitContext
from ninetoothed.backends.emitters.expressions import c_integer_expr
from ninetoothed.ir import ssa


@dataclass(frozen=True)
class ScalarTilePlan:
    body: str
    tasks: str
    scratch_bytes: int
    guard: str | None = None


def plan_scalar_tiles(
    context,
    target,
    *,
    storage,
    budget,
    inline_elementwise=False,
    max_dynamic_extent=0,
):
    if any(
        name.startswith("nt_")
        for name in (*context.variables, *context.outputs, *context.shape_params)
    ):
        return None

    program = context.kernel.ssa

    if program is None or len(program.blocks) != 1:
        return None

    operations = program.blocks[0].operations
    all_ops = tuple(walk_ops(operations))

    loop_products = (
        any(op.opcode == "scf.for" for op in all_ops)
        and sum(op.opcode in ("linalg.dot", "linalg.matmul") for op in all_ops) >= 1
    )
    shape_param_set = frozenset(context.shape_params)

    def _is_broadcast_store(store_type) -> bool:
        if store_type is None or not store_type.shape:
            return False
        axes = tuple(map(str, store_type.shape))
        if all(ax.isdecimal() and int(ax) > 0 for ax in axes):
            return prod(int(ax) for ax in axes) > 1
        if max_dynamic_extent > 0:
            return all(
                (ax.isdecimal() and int(ax) > 0) or ax in shape_param_set
                for ax in axes
            ) and any(ax in shape_param_set for ax in axes)
        return False

    reduction_count = sum(op.opcode.startswith("reduce.") for op in all_ops)
    broadcast_reduction = reduction_count >= 1 and any(
        op.opcode == "mem.store"
        and _is_broadcast_store(context.value_types.get(op.operands[0]))
        for op in operations
    )
    repeated_reductions = reduction_count >= 2 or broadcast_reduction

    if not (loop_products or repeated_reductions):
        return None

    if any(
        op.opcode.startswith("mem.")
        and op.opcode not in ("mem.load", "mem.data_ptr", "mem.store")
        for op in all_ops
    ):
        return None

    if any(op.opcode == "mem.store" for op in all_ops if op not in operations):
        return None

    # This route executes whole tiles per region; elementwise conditions need
    # the original coordinate-aware scalar emitter instead.
    if any(
        op.opcode == "scf.if" and context.value_types[op.operands[0]].shape
        for op in all_ops
    ):
        return None

    yielded = {
        name for op in all_ops if op.opcode == "scf.yield" for name in op.operands
    }
    pure = {
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "arith.truediv",
        "arith.floordiv",
        "arith.mod",
        "arith.neg",
        "arith.cast",
        "arith.bitand",
        "arith.bitor",
        "arith.bitxor",
        "arith.lshift",
        "arith.rshift",
        "cmp.eq",
        "cmp.ne",
        "cmp.lt",
        "cmp.le",
        "cmp.gt",
        "cmp.ge",
        "tensor.zeros",
        "tensor.empty",
    }
    references = Counter(
        name for op in all_ops for name in operation_value_references(op)
    )
    inline = {}
    costs = {}

    for op in all_ops:
        if (
            inline_elementwise
            and op.opcode in pure
            and not op.regions
            and len(op.results) == 1
            and op.results[0].type.kind == "tensor"
            and op.results[0].type.shape
            and op.results[0].name not in yielded
        ):
            name = op.results[0].name
            cost = 1 + sum(costs.get(operand, 0) for operand in op.operands)

            # Count duplicated subexpressions, not just distinct DAG nodes.
            # Cheap sharing can save a large tile, but repeated expansion of a
            # larger expression must stop at an explicit storage boundary.
            if cost * max(1, references[name]) <= 16:
                inline[name] = op
                costs[name] = cost

    @cache
    def dependencies(name):
        op = inline.get(name)

        counts = Counter()

        if op is None:
            counts[name] = 1
        else:
            for operand in op.operands:
                counts.update(dict(dependencies(operand)))
        return tuple(counts.items())

    def operands(op):
        counts = Counter()

        for name in operation_value_references(op):
            counts.update(dict(dependencies(name)))
        return counts

    initial = {}

    for op in all_ops:
        for result, attr in zip(op.results, op.attrs.get("iter_args", ())):
            initial[result.name] = attr["initial"]
            initial[attr["block_arg"]] = attr["initial"]

    lines = []
    ctx = EmitContext(
        target=target,
        kernel=context.kernel,
        program=program,
        operations=context.operations,
        value_types=context.value_types,
        lines=lines,
        memo={},
        tensor_infos=context.tensors,
        output=context.outputs[0],
        output_axes=context.axes,
        index_expr="nt_tile_index",
        inner_index_expr="nt_tile_index",
        outer_index_expr="nt_outer_index",
        mask_expr=None,
        type_initials=initial,
        temp_counter=[0],
        parameter_names=frozenset(
            (*context.variables, *context.outputs, *context.shape_params)
        ),
    )
    slots = []
    active = {}
    declarations = []
    dynamic_symbols = []
    extra_equalities = []

    def _parse_axes(axes):
        if not axes:
            return 1, "1"
        if len(axes) > 2:
            raise ValueError("Nonstatic scalar tile shape.")
        static_prod = 1
        dyn_sym = None
        for ax in axes:
            if ax.isdecimal() and int(ax) > 0:
                static_prod *= int(ax)
            elif max_dynamic_extent > 0 and ax in shape_param_set and dyn_sym is None:
                dyn_sym = ax
            else:
                raise ValueError("Nonstatic scalar tile shape.")
        if dyn_sym is None:
            if static_prod > 8192:
                raise ValueError("Scalar tile exceeds bounded storage.")
            return static_prod, str(static_prod)
        cap = static_prod * max_dynamic_extent
        if cap > 8192:
            raise ValueError("Scalar tile exceeds bounded storage.")
        if dyn_sym not in dynamic_symbols:
            dynamic_symbols.append(dyn_sym)
        expr = dyn_sym if static_prod == 1 else f"(({static_prod}) * ({dyn_sym}))"
        return cap, c_integer_expr(expr)

    def shape(name):
        type_ = context.value_types[name]
        axes = tuple(map(str, type_.shape))

        if type_.kind != "tensor":
            if axes:
                raise ValueError("Shaped pointers require coordinate-aware emission.")
            return ()

        if not axes:
            return ()

        _parse_axes(axes)
        return axes

    def allocate(name, local):
        axes = shape(name)
        count, _count_expr = _parse_axes(axes) if axes else (1, "1")
        witness = common.resolve_value_dtype(name, local)

        if witness.dtype is None:
            raise ValueError("Unresolved scalar tile storage element type.")

        element_dtype = common.normalize_dtype(witness.dtype)
        dtype = target.type_name(element_dtype)
        width = {
            "bool": 1,
            "int8": 1,
            "uint8": 1,
            "int16": 2,
            "uint16": 2,
            "float16": 2,
            "bfloat16": 2,
            "int32": 4,
            "uint32": 4,
            "float32": 4,
            "index": 8,
            "int64": 8,
            "uint64": 8,
            "float64": 8,
        }.get(element_dtype)

        if width is None:
            raise ValueError(
                f"Unsupported scalar tile storage dtype: {element_dtype!r}."
            )

        for index, slot in enumerate(slots):
            if index not in active.values() and slot[:2] == (dtype, count):
                active[name] = index

                return slot[2], axes

        buffer = f"nt_tile_buffer_{len(slots)}"
        active[name] = len(slots)
        slots.append((dtype, count, buffer, width))

        if not callable(storage):
            declarations.append(f"{storage} {dtype} {buffer}[{count}];")

        if sum(n * w for _, n, _, w in slots) > budget:
            raise ValueError("Scalar tile scratch budget exceeded.")
        return buffer, axes

    def fill(destination, value, axes, local):
        index = common.fresh_temp(local, "nt_tile_index")
        _cap, count_expr = _parse_axes(axes) if axes else (1, "1")
        coordinates = common.coords_from_linear(index, axes, target) if axes else ()
        statements = []
        body = local.child(
            lines=statements,
            memo={
                n: v
                for n, v in local.memo.items()
                if not context.value_types.get(n, ssa.Type(kind="scalar")).shape
            },
            coordinate_exprs=coordinates,
            output_axes=axes,
            index_expr=index,
            inner_index_expr=index,
            local_suffix=common.nested_local_suffix(local, index),
        )
        expression = common.emit_element(value, coordinates, body)
        statements.append(f"{destination}[{index}] = {expression};")
        local.lines.append(target.loop_header(index, "0", count_expr, "1"))
        local.lines.extend("    " + statement for statement in statements)
        local.lines.append("}")

    def copy_yields(op, region, local):
        values = region.operations[-1].operands

        for result, value in zip(op.results, values):
            buffer, axes = local.tensor_buffers[result.name]
            fill(buffer, value, axes, local)

    def render(ops, local, protected=frozenset()):
        uses = Counter()

        for op in walk_ops(ops):
            if not (op.results and op.results[0].name in inline):
                uses.update(operands(op))

        for op in ops:
            if op.results and op.results[0].name in inline:
                continue

            if op.opcode == "scf.yield":
                continue

            if op.opcode == "scf.for":
                if set(op.regions[0].operations[-1].operands) & {
                    attr["block_arg"] for attr in op.attrs.get("iter_args", ())
                }:
                    raise ValueError(
                        "Direct carried-buffer yields require a parallel copy."
                    )

                for result, attr in zip(op.results, op.attrs.get("iter_args", ())):
                    buf = allocate(result.name, local)
                    fill(buf[0], attr["initial"], buf[1], local)
                    local.tensor_buffers[result.name] = buf

                loop_var = common.fresh_temp(local, "nt_tile_loop")
                bounds = [common.emit_loop_bound(n, local) for n in op.operands[:3]]
                local.lines.append(target.loop_header(loop_var, *bounds))
                body_lines = []
                buffers = dict(local.tensor_buffers)

                for result, attr in zip(op.results, op.attrs.get("iter_args", ())):
                    buffers[attr["block_arg"]] = buffers[result.name]

                body = local.child(
                    lines=body_lines,
                    memo=dict(local.memo),
                    bindings={
                        **(local.bindings or {}),
                        op.attrs["induction"]: loop_var,
                    },
                    tensor_buffers=buffers,
                )
                keep = frozenset(active)
                render(op.regions[0].operations, body, keep)
                copy_yields(op, op.regions[0], body)

                for name in set(active) - keep:
                    active.pop(name, None)

                local.lines.extend("    " + line for line in body_lines)
                local.lines.append("}")
            elif op.opcode == "scf.if":
                for result in op.results:
                    local.tensor_buffers[result.name] = allocate(result.name, local)

                condition = common.emit_value(op.operands[0], local)

                for i, region in enumerate(op.regions):
                    local.lines.append(f"if ({condition}) {{" if i == 0 else "else {")
                    branch_lines = []
                    branch = local.child(
                        lines=branch_lines,
                        memo=dict(local.memo),
                        tensor_buffers=dict(local.tensor_buffers),
                    )
                    keep = frozenset(active)
                    render(region.operations, branch, keep)
                    copy_yields(op, region, branch)

                    for name in set(active) - keep:
                        active.pop(name, None)

                    local.lines.extend("    " + line for line in branch_lines)
                    local.lines.append("}")
            elif op.opcode == "mem.store":
                value = op.operands[0]
                axes = shape(value)
                _cap, count_expr = _parse_axes(axes) if axes else (1, "1")
                if len(op.operands) >= 2:
                    out_info = context.tensors.get(op.operands[1])
                    out_app = tuple(
                        map(str, ((out_info.attrs or {}) if out_info else {}).get("application_shape", ()))
                    )
                    if out_app and len(out_app) == len(axes):
                        for v_ax, o_ax in zip(axes, out_app):
                            if v_ax != o_ax:
                                if max_dynamic_extent <= 0 or o_ax not in shape_param_set:
                                    raise ValueError("Mismatched scalar tile output shape.")
                                extra_equalities.append((v_ax, o_ax))
                index = common.fresh_temp(local, "nt_tile_store")
                coordinates = common.coords_from_linear(index, axes, target)
                statements = []
                body = local.child(
                    lines=statements,
                    memo=dict(local.memo),
                    coordinate_exprs=coordinates,
                    output_axes=axes,
                    index_expr=index,
                    inner_index_expr=index,
                )
                common.emit_operation(op, body)
                local.lines.append(
                    target.loop_header(index, "0", count_expr, "1")
                )
                local.lines.extend("    " + line for line in statements)
                local.lines.append("}")
            elif op.results and not op.opcode.startswith("dtype."):
                if len(op.results) != 1:
                    raise ValueError("Unsupported multi-result scalar tile operation.")

                name = op.results[0].name

                if shape(name):
                    buffer, axes = allocate(name, local)
                    fill(buffer, name, axes, local)
                    local.tensor_buffers[name] = (buffer, axes)
                else:
                    common.emit_value(name, local)

            for operand, count in operands(op).items():
                uses[operand] -= count

                if uses[operand] == 0 and operand not in protected:
                    active.pop(operand, None)

    try:
        render(operations, ctx)
    except (ValueError, KeyError, IndexError) as error:
        context.lowering_plans["scalar_tile_rejection"] = str(error)

        return None

    if callable(storage):
        declarations = storage(slots)

    prefix = [
        "const int64_t nt_outer_index = (int64_t)(" + target.program_id(0) + ");",
        *declarations,
    ]
    body = c_integer_expr("\n".join((*prefix, *lines)))
    tasks = c_integer_expr(" * ".join(f"({n})" for n in context.outer_axes) or "1")
    guard_terms = [
        f"(({sym}) > 0 && ({sym}) <= {max_dynamic_extent})"
        for sym in dynamic_symbols
    ] + [f"(({lhs}) == ({rhs}))" for lhs, rhs in dict.fromkeys(extra_equalities)]
    dyn_guard = " && ".join(guard_terms) if guard_terms else None

    return ScalarTilePlan(
        body,
        tasks,
        sum(n * w for _, n, _, w in slots),
        guard=dyn_guard,
    )
