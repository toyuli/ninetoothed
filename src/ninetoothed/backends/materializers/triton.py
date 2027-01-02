"""Triton artifact materialization."""

import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import weakref
from dataclasses import dataclass, replace
from pathlib import Path

from ninetoothed.backends.core import BuiltArtifact, Target
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.backends.materializers.base import Materializer
from ninetoothed.backends.toolchain import find_nvcc
from ninetoothed.compiler.cache import (
    TRITON_CACHE_DIR,
    artifact_directory,
    atomic_write_bytes,
    cache_lock,
    compilation_cache_key,
    read_manifest,
    write_manifest,
    write_source,
)
from ninetoothed.compiler.layout_runtime import (
    build_layout_transfer_validator,
    memory_spans_overlap,
    tensor_memory_span,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.targets import runtime_device_types

_TRITON_AOT_LAUNCHER_SCHEMA = 2
_TRITON_MODULE_PATTERN = re.compile(
    r"^CUmodule ([A-Za-z_][A-Za-z0-9_]*)_mod = NULL;$", re.MULTILINE
)
_TRITON_FUNCTION_PATTERN = re.compile(
    r"^CUfunction ([A-Za-z_][A-Za-z0-9_]*)_func = NULL;$", re.MULTILINE
)
_TRITON_LOADER_PATTERN = re.compile(
    r"^void load_([A-Za-z_][A-Za-z0-9_]*)\(\) \{$", re.MULTILINE
)


class TritonMaterializer(Materializer):
    target = Target.TRITON

    def jit_materialize(self, compilation, *, output_dir=None):
        del output_dir

        return _materialize(compilation)

    def aot_build(self, compilation, *, output_dir: str | Path):
        return _aot_materialize(compilation, output_dir=output_dir)

    def load_built_artifact(self, built: BuiltArtifact):
        if built.binary_path is None and built.abi.get("named_layout") is not None:
            from ninetoothed.compiler.runtime import (
                _launch_abi_from_dict,
                _runtime_specs,
                _runtime_wrapper,
                _verified_runtime_launch,
                import_python_module,
            )

            source = write_source(
                built.source.kernel_name,
                built.source.primary_source,
                "triton.py",
                cache_key=built.cache_key,
            )
            module = import_python_module(source)

            return _verified_runtime_launch(
                _runtime_wrapper(
                    getattr(module, built.source.entrypoint),
                    _launch_abi_from_dict(built.abi),
                    specs=_runtime_specs(built.source),
                )
            )

        if built.binary_path is None:
            raise ValueError("Triton built artifact does not contain an AOT binary.")

        from ninetoothed.compiler.runtime import (
            _launch_abi_from_dict,
            _runtime_specs,
        )

        _, function, enter, leave = _load_aot_exports(
            built.binary_path,
            built.source.kernel_name,
        )
        specs = _runtime_specs(built.source)

        abi = _launch_abi_from_dict(built.abi)

        return _aot_wrapper(
            function,
            enter,
            leave,
            abi,
            specs,
            validate_bindings=build_layout_transfer_validator(
                built.source.metadata,
                abi,
            ),
        )


def _ensure_c_compiler() -> None:
    if os.environ.get("CC"):
        return

    candidates = (
        shutil.which("cc"),
        shutil.which("gcc"),
        "/usr/bin/cc",
        "/usr/bin/gcc",
    )

    for candidate in candidates:
        if candidate is not None and Path(candidate).is_file():
            os.environ["CC"] = candidate

            return


def _materialize(compilation, *, _allow_row_companion: bool = True):
    from ninetoothed.backends.materializers._triton_fast_ext import (
        bind_fast_handle_launch,
        get_triton_handle_class,
        try_register_c_fast_plan,
    )
    from ninetoothed.compiler.runtime import (
        Handle,
        _runtime_wrapper,
        _verified_runtime_launch,
        import_python_module,
    )

    _ensure_c_compiler()
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(TRITON_CACHE_DIR))
    module = import_python_module(source)
    launch = getattr(module, artifact.entrypoint)
    kernel = getattr(module, f"{artifact.kernel_name}_kernel", None)
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    validate_bindings = _runtime_binding_validator(compilation)
    candidate_launches = tuple(
        _candidate_launch(compilation, launch, kernel, candidate, validate_bindings)
        for candidate in candidates
    )
    tuner = None

    has_layout_validator = (
        build_layout_transfer_validator(
            getattr(compilation.artifact, "metadata", {}),
            compilation.launch_abi,
        )
        is not None
    )

    if len(candidate_launches) > 1:
        from ninetoothed.auto_tuner import AutoTuner

        class TritonAutoTuner(AutoTuner):
            @staticmethod
            def _make_arg_key(args, kwargs):
                return _triton_specialization_key(compilation, args, kwargs)

        tuner = TritonAutoTuner(
            candidate_launches,
            tuple((cache_key, candidate["id"]) for candidate in candidates),
            cache_namespace=f"jit_{cache_key}",
            validator=_runtime_validator(compilation, validate_bindings),
        )
        wrapped = tuner
    elif candidate_launches:
        wrapped = _single_triton_runtime_launch(
            candidate_launches[0],
            compilation,
            validate_bindings,
            fast_preprocessor=_build_fast_triton_preprocessor(
                compilation,
                check_alias=has_layout_validator,
                need_public_dict=False,
            ),
            fast_direct_safe=True,
        )
    else:
        plain_launch = _attach_direct_dispatch(
            _runtime_wrapper(
                launch,
                compilation.launch_abi,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
                prepare_invocation=_triton_prepare_invocation(
                    launch, kernel, static_bake=True
                ),
                validate_bindings=validate_bindings,
            ),
            compilation.launch_abi,
            {},
            validate_bindings,
        )
        wrapped = _single_triton_runtime_launch(
            plain_launch,
            compilation,
            validate_bindings,
            fast_preprocessor=_build_fast_triton_preprocessor(
                compilation,
                check_alias=has_layout_validator,
                need_public_dict=False,
            ),
            fast_direct_safe=True,
        )

    handle_cls = get_triton_handle_class(Handle)
    handle = handle_cls(compilation, kernel, wrapped, source)
    handle._tuner = tuner
    handle._selected_tuning_candidate = candidates[0] if len(candidates) == 1 else None

    if tuner is not None:
        by_launch = dict(zip(candidate_launches, candidates))
        handle._launch = _tuned_runtime_launch(
            tuner,
            by_launch,
            handle,
            compilation,
            validate_bindings,
            fast_preprocessor=_build_fast_triton_preprocessor(
                compilation,
                check_alias=True,
                need_public_dict=False,
            ),
            fast_direct_safe=True,
        )

    c_sink_box = getattr(handle._launch, "_ninetoothed_c_sink_box", None)
    if c_sink_box is not None:
        c_sink_box[0] = handle

    if _allow_row_companion:
        _maybe_attach_dynamic_row_vector_fast_path(compilation, handle)

    bind_fast_handle_launch(handle, handle._launch)
    return handle


_DYNAMIC_ROW_VECTOR_MAX_EXTENT = 65536
_DIRECT_PLAN_CACHE_SIZE = 8
_DIRECT_PLAN_MISS = object()
_FORCE_PREPARE_SENTINEL = object()
_FAST_LITERAL_SCALAR_TYPES = frozenset(
    {bool, int, float, complex, str, bytes, type(None)}
)


def _alias_frontend_extent_symbols(module, alias_map):
    from collections.abc import Mapping as AbcMapping

    from ninetoothed.ir import AccessMap, IndexExpr
    from ninetoothed.ir.module import FrontendModule, verify_module

    ordered_old = tuple(sorted(alias_map, key=len, reverse=True))

    def sub_text(text: str) -> str:
        res = text
        for old_sym in ordered_old:
            res = re.sub(
                rf"(?<!\w){re.escape(old_sym)}(?!\w)",
                alias_map[old_sym],
                res,
            )
        return res

    def sub_expr(expr):
        return IndexExpr.parse(sub_text(expr.render()))

    def sub_layout(val):
        if isinstance(val, IndexExpr):
            return sub_expr(val)
        if isinstance(val, AccessMap):
            return AccessMap(
                source_indices=tuple(sub_expr(e) for e in val.source_indices),
                linear_index=sub_expr(val.linear_index),
                predicate=sub_expr(val.predicate),
            )
        if isinstance(val, tuple):
            return tuple(sub_layout(item) for item in val)
        if hasattr(val, "__dataclass_fields__"):
            return replace(
                val,
                **{
                    f_name: sub_layout(getattr(val, f_name))
                    for f_name in val.__dataclass_fields__
                },
            )
        return val

    def sub_attr_val(val):
        if isinstance(val, str):
            return sub_text(val)
        if isinstance(val, tuple):
            return tuple(sub_attr_val(item) for item in val)
        if isinstance(val, list):
            return [sub_attr_val(item) for item in val]
        if isinstance(val, AbcMapping):
            return {k: sub_attr_val(v) for k, v in val.items()}
        return val

    def sub_attrs(attrs):
        return {
            k: v
            if (k.startswith("jagged_") and k.endswith("_param"))
            or k
            in {
                "source_name",
                "layout_operations",
                "custom_tiling",
                "named_layout",
            }
            else sub_attr_val(v)
            for k, v in dict(attrs).items()
        }

    new_tensors = tuple(
        replace(
            spec,
            shape=tuple(sub_text(ax) for ax in spec.shape),
            attrs=sub_attrs(spec.attrs),
            layout=sub_layout(spec.layout),
        )
        for spec in module.tensors
    )

    def sub_ssa_type(t):
        return replace(
            t,
            shape=tuple(sub_text(ax) for ax in t.shape),
            attrs=sub_attrs(t.attrs),
        )

    def sub_ssa_val(v):
        return replace(v, type=sub_ssa_type(v.type))

    skip_op_keys = {
        "axis",
        "target",
        "dtype",
        "dtype_ref",
        "subscript",
        "callee",
        "python",
        "source",
        "intrinsic",
        "induction",
        "iter_args",
        "indices",
        "bounds",
        "inclusive",
        "preserve_dtype",
    }

    def sub_block(blk):
        return replace(
            blk,
            args=tuple(sub_ssa_val(a) for a in blk.args),
            operations=tuple(
                replace(
                    op,
                    results=tuple(sub_ssa_val(r) for r in op.results),
                    attrs={
                        k: v if k in skip_op_keys else sub_attr_val(v)
                        for k, v in dict(op.attrs).items()
                    },
                    regions=tuple(sub_block(reg) for reg in op.regions),
                )
                for op in blk.operations
            ),
        )

    new_inputs = tuple(
        replace(
            val,
            type=replace(
                val.type,
                shape=tuple(spec.attrs.get("application_shape", spec.shape)),
                attrs={
                    "ndim": spec.ndim,
                    "constexpr": spec.constexpr,
                    "jagged_dim": spec.jagged_dim,
                    "dtype_level": 0,
                }
                | dict(spec.attrs),
            ),
        )
        for spec, val in zip(new_tensors, module.program.inputs)
    )
    prog_meta = dict(module.program.metadata)
    if "symbols" in prog_meta:
        prog_meta["symbols"] = tuple(
            dict.fromkeys(alias_map.get(s, s) for s in prog_meta["symbols"])
        )

    new_prog = replace(
        module.program,
        inputs=new_inputs,
        outputs=tuple(sub_ssa_val(o) for o in module.program.outputs),
        blocks=tuple(sub_block(b) for b in module.program.blocks),
        metadata=prog_meta,
    )
    new_symbols = tuple(s for s in module.symbols if s not in alias_map)
    new_roles = {
        k: v for k, v in dict(module.symbol_roles).items() if k not in alias_map
    }
    unified = FrontendModule(
        name=f"{module.name}_nt_rowvec",
        tensors=new_tensors,
        program=new_prog,
        symbols=new_symbols,
        symbol_roles=new_roles,
        bindings=dict(module.bindings),
        parameter_defaults=dict(module.parameter_defaults),
        named_layout=module.named_layout,
        meta_domains=dict(module.meta_domains),
        constexpr_values=dict(module.constexpr_values),
        source=module.source,
        version=module.version,
    )
    return verify_module(unified)


def _maybe_attach_dynamic_row_vector_fast_path(compilation, fallback_handle) -> None:
    """Attach a JIT row-vector companion when dynamic `-1` tiles differ only in shape symbol names."""
    try:
        metadata = getattr(compilation.artifact, "metadata", {})
        schedule = metadata.get("ssa_schedule", {})
        reduction = schedule.get("reduction", {})
        if (
            reduction.get("mode") != "scalar-fallback"
            or reduction.get("reason")
            != "store target does not match the reduction value domain"
            or not reduction.get("emittable", True)
        ):
            return

        request = getattr(compilation, "request", None)
        frontend = getattr(request, "frontend", None) if request is not None else None
        abi = compilation.launch_abi
        if (
            frontend is None
            or frontend.named_layout is not None
            or abi.symbol_constraints
            or not abi.outputs
        ):
            return

        import torch
        from ninetoothed.compiler.driver import DEFAULT_COMPILER

        torch_tensor_type = getattr(torch, "Tensor", None)
        if not isinstance(torch_tensor_type, type):
            return

        public_args = tuple(abi.public_args)
        pos_by_name = {name: idx for idx, name in enumerate(public_args)}
        if len(pos_by_name) != len(public_args):
            return

        ranked_specs = [s for s in frontend.tensors if s.ndim > 0 and not s.constexpr]
        if len(ranked_specs) < 2:
            return
        if any(
            s.jagged_dim is not None
            or s.layout is None
            or len(s.layout.levels) != 1
            or tuple(s.attrs.get("layout_operations", ())) != ("tile",)
            or s.attrs.get("custom_tiling", True)
            for s in ranked_specs
        ):
            return

        output_set = set(abi.outputs)
        ref_spec = next(
            (s for s in ranked_specs if s.name not in output_set and s.ndim >= 2),
            None,
        )
        if ref_spec is None:
            return

        ref_ndim = ref_spec.ndim
        ref_src_shape = tuple(str(d) for d in ref_spec.attrs.get("source_shape", ()))
        if len(ref_src_shape) != ref_ndim or any(
            not sym.isidentifier()
            or frontend.symbol_roles.get(sym) != "extent"
            or sym in frontend.bindings
            for sym in ref_src_shape
        ):
            return

        alias_map = {}
        aligned_positions = []
        ref_pos = pos_by_name[ref_spec.name]

        for s in ranked_specs:
            if s is ref_spec:
                continue
            if s.ndim != ref_ndim:
                return
            s_src_shape = tuple(str(d) for d in s.attrs.get("source_shape", ()))
            if len(s_src_shape) != ref_ndim:
                return
            for s_sym, r_sym in zip(s_src_shape, ref_src_shape):
                if s_sym == r_sym:
                    continue
                if (
                    not s_sym.isidentifier()
                    or frontend.symbol_roles.get(s_sym) != "extent"
                    or s_sym in frontend.bindings
                    or s_sym in alias_map
                ):
                    return
                alias_map[s_sym] = r_sym
            aligned_positions.append(pos_by_name[s.name])

        if not alias_map or not aligned_positions:
            return

        unified_frontend = _alias_frontend_extent_symbols(frontend, alias_map)
        vec_request = replace(
            request,
            frontend=unified_frontend,
            kernel_name=f"{compilation.artifact.kernel_name}_nt_rowvec",
        )
        vec_compilation = DEFAULT_COMPILER.compile(vec_request)
        vec_red = (
            vec_compilation.artifact.metadata.get("ssa_schedule", {}).get(
                "reduction", {}
            )
        )
        if vec_red.get("mode") != "row-vector":
            return

        extent_sym = str(vec_red.get("extent", ""))
        if extent_sym not in ref_src_shape:
            return
        red_axis = ref_src_shape.index(extent_sym)
        limit = min(
            _DYNAMIC_ROW_VECTOR_MAX_EXTENT,
            int(
                vec_compilation.artifact.metadata.get("vector_numel_limit")
                or _DYNAMIC_ROW_VECTOR_MAX_EXTENT
            ),
        )

        vec_handle = _materialize(vec_compilation, _allow_row_companion=False)
        vec_launch = vec_handle._launch
        fallback_launch = fallback_handle._launch
        n_public = len(public_args)
        aligned_positions_tuple = tuple(aligned_positions)
        vec_mono_box = getattr(vec_launch, "_ninetoothed_mono_box", None)
        vec_force_box = getattr(vec_launch, "_ninetoothed_force_prepare_box", None)

        ns = {
            "_Tensor": torch_tensor_type,
            "_vec_launch": vec_launch,
            "_fallback_launch": fallback_launch,
            "_vec_mono_box": vec_mono_box,
            "_vec_force_box": vec_force_box,
            "_MISS": _DIRECT_PLAN_MISS,
            "_FORCE_PREPARE": _FORCE_PREPARE_SENTINEL,
        }
        guard_conds = [
            f"type(args[{ref_pos}]) is _Tensor",
            f"len(sh_ref := args[{ref_pos}].shape) == {ref_ndim}",
            f"0 < sh_ref[{red_axis}] <= {limit}",
        ]
        for p in aligned_positions_tuple:
            guard_conds.append(f"type(args[{p}]) is _Tensor")
            guard_conds.append(f"args[{p}].shape == sh_ref")

        if vec_mono_box is not None and vec_force_box is not None:
            src = (
                "def dual_launch(*args, **kwargs):\n"
                "    if not kwargs:\n"
                "        if _vec_force_box[0]:\n"
                "            return _vec_launch(*args)\n"
                "        mf = _vec_mono_box[0]\n"
                "        if mf is not None:\n"
                "            hit = mf(args)\n"
                "            if hit is not _MISS:\n"
                "                if hit is not _FORCE_PREPARE:\n"
                "                    return hit\n"
                "                _vec_force_box[0] = True\n"
                "                return _vec_launch(*args)\n"
                f"        if len(args) == {n_public} and ({' and '.join(guard_conds)}):\n"
                "            return _vec_launch(*args)\n"
                "    return _fallback_launch(*args, **kwargs)\n"
            )
        else:
            src = (
                "def dual_launch(*args, **kwargs):\n"
                f"    if not kwargs and len(args) == {n_public} and ({' and '.join(guard_conds)}):\n"
                "        return _vec_launch(*args)\n"
                "    return _fallback_launch(*args, **kwargs)\n"
            )
        exec(compile(src, "<ninetoothed-triton-rowvec-dual>", "exec"), ns)
        dual_launch = ns["dual_launch"]
        if hasattr(fallback_launch, "_ninetoothed_prepare"):
            dual_launch._ninetoothed_prepare = fallback_launch._ninetoothed_prepare
        if hasattr(fallback_launch, "_ninetoothed_invoke_prepared"):
            dual_launch._ninetoothed_invoke_prepared = (
                fallback_launch._ninetoothed_invoke_prepared
            )
        vec_c_sink = getattr(vec_launch, "_ninetoothed_c_sink_box", None)
        if vec_c_sink is not None:
            vec_c_sink[0] = fallback_handle
        fallback_handle._row_vector_companion = vec_handle
        fallback_handle._launch = dual_launch
    except Exception:  # noqa: BLE001
        return


def _has_nan_runtime_scalar(args, kwargs):
    for val in (*args, *kwargs.values()):
        val_type = type(val)
        if val_type is float and val != val:
            return True
        if val_type is complex and (val.real != val.real or val.imag != val.imag):
            return True
    return False


def _plain_tensor_weakrefs(args, kwargs):
    refs = []
    for val in (*args, *kwargs.values()):
        if getattr(val, "shape", None) is not None and hasattr(val, "dtype"):
            try:
                refs.append(weakref.ref(val))
            except TypeError:
                return ()
    return tuple(refs)


def _build_fast_triton_preprocessor(
    compilation,
    *,
    check_alias: bool,
    need_public_dict: bool,
):
    """Pre-compile positional plain-tensor validation, alias check, and key lookup.

    Returns ``None`` when the ABI uses named layouts, symbol constraints, jagged
    bindings, or read-write self-aliasing.  At call time, any non-positional call,
    non-plain tensor, 0-d tensor scalar, empty tensor, storage overlap, or
    contract mismatch returns ``None`` so the authoritative slow path runs
    unchanged and raises its exact exception.
    """
    from ninetoothed.compiler.runtime import _runtime_literal_key

    abi = compilation.launch_abi
    specs = tuple(getattr(compilation.kernel, "tensors", ()) or ())

    if abi.named_layout is not None:
        return None

    if any(
        "symbol" not in constraint for constraint in (abi.symbol_constraints or ())
    ):
        return None

    if any("named_layout" in (getattr(spec, "attrs", None) or {}) for spec in specs):
        return None

    if any(binding.kind.startswith("jagged_") for binding in abi.kernel_args):
        return None

    public_args = tuple(abi.public_args)
    n_public = len(public_args)
    pos_by_name = {name: idx for idx, name in enumerate(public_args)}

    if len(pos_by_name) != n_public:
        return None

    try:
        import torch
    except ImportError:
        return None

    torch_tensor_type = getattr(torch, "Tensor", None)

    if not isinstance(torch_tensor_type, type):
        return None

    dtype_map = {}
    for dt_name in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        dt_obj = getattr(torch, dt_name, None)
        if dt_obj is not None:
            dtype_map[dt_name] = dt_obj

    spec_by_name = {spec.name: spec for spec in specs}
    if any(name not in pos_by_name for name in spec_by_name):
        return None

    memory_sources = {
        binding.source
        for binding in abi.kernel_args
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}
    }
    allowed_devices = frozenset(
        str(dt).lower() for dt in runtime_device_types(compilation)
    )

    tensor_rules = []
    scalar_positions = []

    for idx, name in enumerate(public_args):
        spec = spec_by_name.get(name)
        if spec is None:
            scalar_positions.append(idx)
            continue

        attrs = getattr(spec, "attrs", None) or {}
        source_ndim = int(attrs.get("source_ndim", spec.ndim))

        if source_ndim == 0 and name not in memory_sources:
            scalar_positions.append(idx)
            continue

        static_dims = []
        for axis, expected_dim in enumerate(attrs.get("source_shape", ())):
            try:
                static_dims.append((axis, int(expected_dim)))
            except (TypeError, ValueError):
                continue

        source_dtype = attrs.get("source_dtype", spec.dtype)
        expected_torch_dt = None
        if source_dtype is not None:
            canon = normalize_dtype(str(source_dtype))
            expected_torch_dt = dtype_map.get(canon)
            if expected_torch_dt is None:
                return None

        tensor_rules.append(
            (idx, source_ndim, tuple(static_dims), expected_torch_dt)
        )

    tensor_pos_set = {rule[0] for rule in tensor_rules}
    constraint_checks = []
    for constraint in abi.symbol_constraints or ():
        obs_list = tuple(constraint.get("bindings", ()))
        if not obs_list:
            continue
        obs_exprs = []
        for obs in obs_list:
            t_name = obs.get("tensor")
            kind = obs.get("kind")
            dim = obs.get("dim")
            if (
                t_name not in pos_by_name
                or pos_by_name[t_name] not in tensor_pos_set
                or kind not in {"shape", "stride"}
                or not isinstance(dim, int)
            ):
                return None
            t_pos = pos_by_name[t_name]
            t_ndim = next(r[1] for r in tensor_rules if r[0] == t_pos)
            if not (0 <= dim < t_ndim):
                return None
            obs_exprs.append(
                f"sh_{t_pos}[{dim}]"
                if kind == "shape"
                else f"a_{t_pos}.stride()[{dim}]"
            )
        fixed_val = constraint.get("value")
        if fixed_val is not None:
            try:
                fixed_int = int(fixed_val)
            except (TypeError, ValueError):
                return None
            constraint_checks.append(f"{obs_exprs[0]} != {fixed_int}")
        for other_expr in obs_exprs[1:]:
            constraint_checks.append(f"{other_expr} != {obs_exprs[0]}")

    empty_names = abi.outputs or tuple(
        binding.source
        for binding in abi.kernel_args
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}
        and binding.source is not None
    )
    empty_tensor_positions = tuple(
        dict.fromkeys(
            pos_by_name[name]
            for name in empty_names
            if name in pos_by_name and pos_by_name[name] in tensor_pos_set
        )
    )
    if any(
        name in pos_by_name and pos_by_name[name] not in tensor_pos_set
        for name in empty_names
    ):
        return None

    writer_positions = ()
    reader_positions = ()

    if check_alias:
        output_names = set(abi.outputs)
        phys_access = {}
        for binding in abi.kernel_args:
            if binding.source not in pos_by_name or binding.kind not in {
                "tensor",
                "scalar",
                "constexpr",
            }:
                continue
            if binding.kind in {"scalar", "constexpr"}:
                if pos_by_name[binding.source] in tensor_pos_set:
                    return None
                continue
            acc = binding.access or (
                "read_write" if binding.source in output_names else "read"
            )
            prev = phys_access.get(binding.source)
            if prev is not None and prev != acc:
                acc = "read_write"
            phys_access[binding.source] = acc

        if any(acc == "read_write" for acc in phys_access.values()):
            return None

        writer_positions = tuple(
            pos_by_name[name]
            for name, acc in phys_access.items()
            if acc == "write"
        )
        reader_positions = tuple(
            pos_by_name[name]
            for name, acc in phys_access.items()
            if acc == "read"
        )

    tensor_rules = tuple(tensor_rules)
    scalar_positions = tuple(scalar_positions)
    key_cache = {}
    span_positions = tuple(dict.fromkeys((*writer_positions, *reader_positions)))
    span_pos_index = {pos: idx for idx, pos in enumerate(span_positions)}

    def _slow_non_overlap(args):
        for w_idx in writer_positions:
            w = args[w_idx]
            _, w_lo, w_hi = tensor_memory_span(w)
            if w_lo is None or w_hi is None:
                return False
            for r_idx in reader_positions:
                r = args[r_idx]
                if r is w:
                    return False
                _, r_lo, r_hi = tensor_memory_span(r)
                if r_lo is None or r_hi is None:
                    return False
                if w_lo < r_hi and r_lo < w_hi:
                    return False
        return True

    def _populate_cache(fast_tuple, args):
        if tensor_rules:
            first_dev = args[tensor_rules[0][0]].device
            if first_dev.type not in allowed_devices:
                return None
        for idx in empty_tensor_positions:
            if args[idx].numel() == 0:
                return None
        str_key = _triton_specialization_key(compilation, args, {})
        plan_key = (str_key, n_public, ())
        contig_bytes = None
        if span_positions:
            sizes = []
            all_contig = True
            for pos in span_positions:
                t = args[pos]
                sh_p = t.shape
                st_p = t.stride()
                if sh_p and all(d > 0 for d in sh_p) and all(s >= 0 for s in st_p):
                    span_elems = 1 + sum((d - 1) * s for d, s in zip(sh_p, st_p))
                    sizes.append(span_elems * t.element_size())
                elif len(sh_p) == 0:
                    sizes.append(t.element_size())
                else:
                    all_contig = False
                    break
            if all_contig:
                contig_bytes = tuple(sizes)
        entry = (str_key, plan_key, contig_bytes)
        if len(key_cache) >= _DIRECT_PLAN_CACHE_SIZE:
            key_cache.pop(next(iter(key_cache)))
        key_cache[fast_tuple] = entry
        return entry

    ns = {
        "_Tensor": torch_tensor_type,
        "_SCALAR_TYPES": _FAST_LITERAL_SCALAR_TYPES,
        "_lit_key": _runtime_literal_key,
        "_cache": key_cache,
        "_populate": _populate_cache,
        "_slow_non_overlap": _slow_non_overlap,
        "_public_args": public_args,
        "_m_ft": [None],
        "_m_ent": [None],
    }
    lines = [
        "def preprocess(args, kwargs):",
        f"    if kwargs or len(args) != {n_public}:",
        "        return None",
    ]
    key_exprs = []
    first_tensor_idx = tensor_rules[0][0] if tensor_rules else None

    for idx, expected_ndim, static_dims, expected_dt in tensor_rules:
        lines.append(f"    a_{idx} = args[{idx}]")
        lines.append(f"    if type(a_{idx}) is not _Tensor:")
        lines.append("        return None")
        lines.append(f"    sh_{idx} = a_{idx}.shape")
        lines.append(f"    if len(sh_{idx}) != {expected_ndim}:")
        lines.append("        return None")
        for axis, exp_dim in static_dims:
            lines.append(f"    if sh_{idx}[{axis}] != {exp_dim}:")
            lines.append("        return None")
        lines.append(f"    dt_{idx} = a_{idx}.dtype")
        if expected_dt is not None:
            dt_var = f"_exp_dt_{idx}"
            ns[dt_var] = expected_dt
            lines.append(f"    if dt_{idx} is not {dt_var}:")
            lines.append("        return None")
        if idx == first_tensor_idx:
            lines.append(f"    dev_0 = a_{idx}.device")
            key_exprs.extend((f"sh_{idx}", f"a_{idx}.stride()", f"dt_{idx}", "dev_0"))
        else:
            lines.append(f"    if a_{idx}.device != dev_0:")
            lines.append("        return None")
            key_exprs.extend((f"sh_{idx}", f"a_{idx}.stride()", f"dt_{idx}"))

    for c_chk in constraint_checks:
        lines.append(f"    if {c_chk}:")
        lines.append("        return None")

    for idx in scalar_positions:
        lines.append(f"    sc_{idx} = args[{idx}]")
        lines.append(f"    st_{idx} = type(sc_{idx})")
        lines.append(f"    if st_{idx} not in _SCALAR_TYPES:")
        lines.append("        return None")
        lines.append(f"    if st_{idx} is float and sc_{idx} != sc_{idx}:")
        lines.append("        return None")
        lines.append(
            f"    if st_{idx} is complex and (sc_{idx}.real != sc_{idx}.real or sc_{idx}.imag != sc_{idx}.imag):"
        )
        lines.append("        return None")
        key_exprs.extend((f"st_{idx}", f"_lit_key(sc_{idx})"))

    tuple_expr = "(" + ", ".join(key_exprs) + ("," if len(key_exprs) == 1 else "") + ")"
    lines.append(f"    ft = {tuple_expr}")
    lines.append("    if ft == _m_ft[0]:")
    lines.append("        entry = _m_ent[0]")
    lines.append("    else:")
    lines.append("        entry = _cache.get(ft)")
    lines.append("        if entry is None:")
    lines.append("            entry = _populate(ft, args)")
    lines.append("            if entry is None:")
    lines.append("                return None")
    lines.append("        _m_ft[0] = ft")
    lines.append("        _m_ent[0] = entry")

    if writer_positions and reader_positions:
        lines.append("    cb = entry[2]")
        lines.append("    if cb is not None:")
        for pos in span_positions:
            lines.append(f"        ptr_{pos} = a_{pos}.data_ptr()")
        for w_idx in writer_positions:
            w_bi = span_pos_index[w_idx]
            for r_idx in reader_positions:
                r_bi = span_pos_index[r_idx]
                lines.append(
                    f"        if ptr_{w_idx} < ptr_{r_idx} + cb[{r_bi}] and ptr_{r_idx} < ptr_{w_idx} + cb[{w_bi}]:"
                )
                lines.append("            return None")
        lines.append("    elif not _slow_non_overlap(args):")
        lines.append("        return None")

    if need_public_dict:
        lines.append(
            "    return entry[0], dict(zip(_public_args, args)), entry[1], entry[2]"
        )
    else:
        lines.append("    return entry[0], None, entry[1], entry[2]")

    id_exprs = [f"id(args[{idx}])" for idx, _, _, _ in tensor_rules]
    for idx in scalar_positions:
        id_exprs.append(f"(type(args[{idx}]), _lit_key(args[{idx}]))")
    id_tuple_expr = (
        "(" + ", ".join(id_exprs) + ("," if len(id_exprs) == 1 else "") + ")"
    )
    lines.append(f"def fast_ids(args):\n    return {id_tuple_expr}")

    exec(compile("\n".join(lines), "<ninetoothed-fast-triton-pre>", "exec"), ns)

    raw_preprocess = ns["preprocess"]
    fast_ids_fn = ns["fast_ids"]

    track_positions = tuple(
        pos_by_name[name]
        for name in abi.outputs
        if name in pos_by_name and pos_by_name[name] in tensor_pos_set
    )
    if not track_positions and tensor_rules:
        track_positions = (tensor_rules[-1][0],)

    mono_eligible = not any(
        binding.kind in {"scalar", "constexpr"}
        and pos_by_name.get(binding.source) in tensor_pos_set
        for binding in abi.kernel_args
    )
    has_outputs = bool(abi.outputs)
    first_output_pos = (
        public_args.index(abi.outputs[0])
        if has_outputs and abi.outputs[0] in public_args
        else None
    )

    def preprocess(args, kwargs):
        res = raw_preprocess(args, kwargs)
        if res is None:
            return None
        return res[0], res[1]

    preprocess._ninetoothed_fast_raw = raw_preprocess
    preprocess._ninetoothed_fast_ids = fast_ids_fn
    preprocess._ninetoothed_track_positions = track_positions
    preprocess._ninetoothed_fast_spec = (
        {
            "n_public": n_public,
            "tensor_rules": tensor_rules,
            "scalar_positions": scalar_positions,
            "writer_positions": writer_positions,
            "reader_positions": reader_positions,
            "span_positions": span_positions,
            "span_pos_index": span_pos_index,
            "slow_non_overlap": _slow_non_overlap,
            "track_positions": track_positions,
            "has_outputs": has_outputs,
            "first_output_pos": first_output_pos,
        }
        if mono_eligible
        and n_public > 0
        and (not has_outputs or first_output_pos is not None)
        else None
    )
    return preprocess


_EMPTY_KWARGS = {}


def _attach_direct_dispatch(wrapped, abi, meta_values, validate_bindings):
    from ninetoothed.compiler.runtime import _first_output, _first_output_from_call

    direct_eligible = abi.named_layout is None and not any(
        binding.kind.startswith("jagged_") for binding in abi.kernel_args
    )
    has_outputs = bool(abi.outputs)
    first_output_pos = (
        abi.public_args.index(abi.outputs[0])
        if has_outputs and abi.outputs[0] in abi.public_args
        else None
    )
    direct_plans = {}

    def record_direct(plan_key, args, kwargs, prepared):
        if not direct_eligible or prepared.empty:
            return

        invocation_plan = prepared.invocation_plan

        if invocation_plan is None or (
            getattr(invocation_plan, "requires_values", True) is not False
        ):
            return

        if _has_nan_runtime_scalar(args, kwargs):
            return

        arg_types = (
            tuple(type(val) for val in args),
            tuple((name, type(val)) for name, val in kwargs.items()) if kwargs else (),
        )
        direct_plans.pop(plan_key, None)

        if len(direct_plans) >= _DIRECT_PLAN_CACHE_SIZE:
            direct_plans.pop(next(iter(direct_plans)))

        direct_plans[plan_key] = (arg_types, invocation_plan)

    def try_direct(plan_key, args, kwargs, public):
        entry = direct_plans.get(plan_key)

        if entry is None:
            return _DIRECT_PLAN_MISS

        arg_types, invocation_plan = entry

        if tuple(type(val) for val in args) != arg_types[0]:
            return _DIRECT_PLAN_MISS

        if (
            tuple((name, type(val)) for name, val in kwargs.items()) if kwargs else ()
        ) != arg_types[1]:
            return _DIRECT_PLAN_MISS

        if _has_nan_runtime_scalar(args, kwargs):
            return _DIRECT_PLAN_MISS

        if validate_bindings is not None:
            try:
                validate_bindings(dict(public) | meta_values)
            except Exception:  # noqa: BLE001
                return _DIRECT_PLAN_MISS

        result = invocation_plan((), args, kwargs)

        if result is not None and not has_outputs:
            return result
        if public is not None:
            return _first_output(abi, public)
        return _first_output_from_call(abi, args, kwargs)

    def try_direct_fast(plan_key, args):
        entry = direct_plans.get(plan_key)

        if entry is None:
            return _DIRECT_PLAN_MISS

        result = entry[1].call(args, _EMPTY_KWARGS)

        if not has_outputs:
            return result
        if first_output_pos is not None:
            return args[first_output_pos]
        return _first_output_from_call(abi, args, _EMPTY_KWARGS)

    def get_direct_call(plan_key):
        entry = direct_plans.get(plan_key)
        return None if entry is None else entry[1].call

    wrapped._ninetoothed_has_direct = lambda: bool(direct_plans)
    wrapped._ninetoothed_record_direct = record_direct
    wrapped._ninetoothed_try_direct = try_direct
    wrapped._ninetoothed_try_direct_fast = try_direct_fast
    wrapped._ninetoothed_get_direct_call = get_direct_call

    return wrapped


def _is_strict_contiguous_layout(shape: tuple, stride: tuple) -> bool:
    if len(shape) != len(stride):
        return False
    if not shape:
        return True
    expected = 1
    for size, st in zip(reversed(shape), reversed(stride)):
        if size <= 1 or st != expected:
            return False
        expected *= size
    return True


def _compile_monomorphic_ck_launcher(
    fast_spec,
    ck_spec,
    contig_bytes,
    sample_args,
    guard_id_box,
    *,
    selected_candidate=None,
    handle=None,
):
    from ninetoothed.compiler.runtime import _runtime_literal_key

    if fast_spec is None or ck_spec is None:
        return None

    try:
        import torch

        n_public = fast_spec["n_public"]
        if len(sample_args) != n_public:
            return None

        tensor_rules = fast_spec["tensor_rules"]
        scalar_positions = fast_spec["scalar_positions"]
        writer_positions = fast_spec["writer_positions"]
        reader_positions = fast_spec["reader_positions"]
        span_positions = fast_spec["span_positions"]
        span_pos_index = fast_spec["span_pos_index"]
        track_positions = fast_spec["track_positions"]
        has_outputs = fast_spec["has_outputs"]
        first_output_pos = fast_spec["first_output_pos"]

        tensor_pos_set = {r[0] for r in tensor_rules}
        scalar_pos_set = set(scalar_positions)

        is_v33 = ck_spec["is_v33"]
        exp_dev = ck_spec["exp_dev"]
        plan_descriptors = ck_spec["plan_descriptors"]
        non_constexpr_indices = ck_spec["non_constexpr_indices"]
        grid_0, grid_1, grid_2 = ck_spec["grid"]

        ns = dict(ck_spec["base_ns"])
        ns["_MISS"] = _DIRECT_PLAN_MISS
        ns["_FORCE_PREPARE"] = _FORCE_PREPARE_SENTINEL
        ns["_guard_id_box"] = guard_id_box
        ns["_lit_key"] = _runtime_literal_key
        ns["_wref"] = weakref.ref
        ns["_slow_non_overlap"] = fast_spec["slow_non_overlap"]

        outer_conds = list(ck_spec["outer_conds"])
        call_arg_exprs = []
        kernel_tensor_align = {}

        for idx, (kind, payload, is_tensor, is_aligned16) in enumerate(
            plan_descriptors
        ):
            if kind == "literal":
                if payload is None or type(payload) in (int, bool):
                    call_arg_exprs.append(repr(payload))
                else:
                    lit_name = f"_klit_{idx}"
                    ns[lit_name] = payload
                    call_arg_exprs.append(lit_name)
            elif kind == "positional":
                pos = payload
                if not isinstance(pos, int) or not (0 <= pos < n_public):
                    return None
                call_arg_exprs.append(f"a_{pos}")
                if is_tensor:
                    if pos not in tensor_pos_set:
                        return None
                    prev_align = kernel_tensor_align.get(pos)
                    if prev_align is not None and prev_align != is_aligned16:
                        return None
                    kernel_tensor_align[pos] = is_aligned16
                else:
                    if pos not in scalar_pos_set:
                        return None
            else:
                return None

        bind_lines = [f"    a_{i} = args[{i}]" for i in range(n_public)]
        meta_conds = []

        for pos, _ndim, _sdims, _edt in tensor_rules:
            sample_t = sample_args[pos]
            if type(sample_t) is not torch.Tensor:
                return None
            sh_tuple = tuple(sample_t.shape)
            st_tuple = tuple(sample_t.stride())
            sh_var = f"_tsh_{pos}"
            dt_var = f"_tdt_{pos}"
            ns[sh_var] = torch.Size(sh_tuple)
            ns[dt_var] = sample_t.dtype
            meta_conds.append(f"type(a_{pos}) is _Tensor")
            meta_conds.append(f"a_{pos}.dtype is {dt_var}")
            meta_conds.append(f"a_{pos}.shape == {sh_var}")
            if len(sh_tuple) > 0:
                if _is_strict_contiguous_layout(sh_tuple, st_tuple):
                    meta_conds.append(f"a_{pos}.is_contiguous()")
                else:
                    st_var = f"_tst_{pos}"
                    ns[st_var] = st_tuple
                    meta_conds.append(f"a_{pos}.stride() == {st_var}")
            is_cuda_match = False
            if getattr(sample_t, "is_cuda", False) and isinstance(exp_dev, int):
                try:
                    is_cuda_match = sample_t.get_device() == exp_dev
                except Exception:  # noqa: BLE001
                    is_cuda_match = False
            if is_cuda_match:
                meta_conds.append(f"a_{pos}.is_cuda")
                meta_conds.append(f"a_{pos}.get_device() == _exp_dev")
            else:
                tdev_var = f"_tdev_{pos}"
                ns[tdev_var] = sample_t.device
                meta_conds.append(f"a_{pos}.device == {tdev_var}")

        for pos in scalar_positions:
            sample_sc = sample_args[pos]
            sc_type = type(sample_sc)
            if sc_type not in _FAST_LITERAL_SCALAR_TYPES:
                return None
            if sc_type is float and sample_sc != sample_sc:
                return None
            if sc_type is complex and (
                sample_sc.real != sample_sc.real or sample_sc.imag != sample_sc.imag
            ):
                return None
            if sample_sc is None:
                meta_conds.append(f"a_{pos} is None")
            elif sc_type is bool:
                meta_conds.append(f"a_{pos} is {'True' if sample_sc else 'False'}")
            elif (sc_type is float and sample_sc == 0.0) or sc_type is complex:
                sct_var = f"_sct_{pos}"
                sck_var = f"_sck_{pos}"
                ns[sct_var] = sc_type
                ns[sck_var] = _runtime_literal_key(sample_sc)
                meta_conds.append(f"type(a_{pos}) is {sct_var}")
                meta_conds.append(f"_lit_key(a_{pos}) == {sck_var}")
            else:
                sct_var = f"_sct_{pos}"
                scv_var = f"_scv_{pos}"
                ns[sct_var] = sc_type
                ns[scv_var] = sample_sc
                meta_conds.append(f"type(a_{pos}) is {sct_var}")
                meta_conds.append(f"a_{pos} == {scv_var}")

        has_alias_check = bool(writer_positions and reader_positions)
        use_fast_span = has_alias_check and contig_bytes is not None
        alt_mono_box = [None]
        ns["_alt_mono_box"] = alt_mono_box

        ptr_positions = tuple(
            dict.fromkeys(
                (
                    *kernel_tensor_align.keys(),
                    *(span_positions if use_fast_span else ()),
                )
            )
        )
        ptr_bind_lines = [f"    p_{pos} = a_{pos}.data_ptr()" for pos in ptr_positions]
        span_conds = []
        align_conds = []
        aligned_ptr_names = [
            f"p_{pos}" for pos, aligned in kernel_tensor_align.items() if aligned
        ]
        unaligned_ptr_names = [
            f"p_{pos}" for pos, aligned in kernel_tensor_align.items() if not aligned
        ]
        for pname in aligned_ptr_names:
            span_conds.append(f"{pname} != 0")
        if len(aligned_ptr_names) == 1:
            align_conds.append(f"({aligned_ptr_names[0]} & 15) == 0")
        elif len(aligned_ptr_names) > 1:
            align_conds.append(f"(({' | '.join(aligned_ptr_names)}) & 15) == 0")
        for pname in unaligned_ptr_names:
            align_conds.append(f"({pname} & 15) != 0")

        if use_fast_span:
            for w_idx in writer_positions:
                w_bytes = int(contig_bytes[span_pos_index[w_idx]])
                for r_idx in reader_positions:
                    r_bytes = int(contig_bytes[span_pos_index[r_idx]])
                    span_conds.append(
                        f"(p_{w_idx} >= p_{r_idx} + {r_bytes} or p_{r_idx} >= p_{w_idx} + {w_bytes})"
                    )

        run_arg_exprs = (
            call_arg_exprs
            if is_v33
            else [call_arg_exprs[idx] for idx in non_constexpr_indices]
        )
        extra_run_args = (", " + ", ".join(run_arg_exprs)) if run_arg_exprs else ""

        lines = [
            "def mono_fast(args):",
            "    gid = _guard_id_box[0]",
            f"    if len(args) != {n_public} or (gid and (gid < 0 or id(args[-1]) == gid)):",
            "        return _MISS",
            "    dev = _get_dev()",
            f"    if not ({' and '.join(outer_conds)}):",
            "        return _MISS",
        ]
        lines.extend(bind_lines)
        if meta_conds:
            lines.append(f"    if not ({' and '.join(meta_conds)}):")
            lines.append("        return _MISS")
        lines.extend(ptr_bind_lines)
        if span_conds:
            lines.append(f"    if not ({' and '.join(span_conds)}):")
            lines.append("        return _MISS")
        if has_alias_check and not use_fast_span:
            lines.append("    if not _slow_non_overlap(args):")
            lines.append("        return _MISS")
        if align_conds:
            lines.append(f"    if not ({' and '.join(align_conds)}):")
            lines.append("        alt = _alt_mono_box[0]")
            lines.append("        return _MISS if alt is None else alt(args)")

        tensor_id_exprs = [f"id(a_{pos})" for pos, _, _, _ in tensor_rules]
        has_tracking = bool(track_positions and tensor_id_exprs)
        seed_fn = None
        if has_tracking:
            ids_tuple_expr = (
                "("
                + ", ".join(tensor_id_exprs)
                + ("," if len(tensor_id_exprs) == 1 else "")
                + ")"
            )
            if len(track_positions) == 1:
                tpos = track_positions[0]
                st_box = [
                    tuple(id(sample_args[pos]) for pos, _, _, _ in tensor_rules),
                    weakref.ref(sample_args[tpos]),
                ]
                ns["_st"] = st_box
                lines.extend(
                    (
                        f"    cur_ids = {ids_tuple_expr}",
                        "    if cur_ids == _st[0]:",
                        "        r0 = _st[1]",
                        "        if r0 is not None and r0() is not None:",
                        "            _st[0] = None",
                        "            _st[1] = None",
                        "            return _FORCE_PREPARE",
                    )
                )

                def _seed_single(cur_args, _tpos=tpos, _tr=tensor_rules, _box=st_box):
                    _box[0] = tuple(id(cur_args[p]) for p, _, _, _ in _tr)
                    _box[1] = weakref.ref(cur_args[_tpos])

                seed_fn = _seed_single
            else:
                st_box = [
                    tuple(id(sample_args[pos]) for pos, _, _, _ in tensor_rules),
                    _capture_track_refs(sample_args, track_positions),
                ]
                ns["_st"] = st_box
                ns["_track_pos"] = track_positions
                ns["_refs_alive"] = _track_refs_alive
                ns["_cap_refs"] = _capture_track_refs
                lines.extend(
                    (
                        f"    cur_ids = {ids_tuple_expr}",
                        "    if cur_ids == _st[0] and _refs_alive(_st[1]):",
                        "        _st[0] = None",
                        "        _st[1] = ()",
                        "        return _FORCE_PREPARE",
                    )
                )

                def _seed_multi(
                    cur_args, _tp=track_positions, _tr=tensor_rules, _box=st_box
                ):
                    _box[0] = tuple(id(cur_args[p]) for p, _, _, _ in _tr)
                    _box[1] = _capture_track_refs(cur_args, _tp)

                seed_fn = _seed_multi

        lines.append(
            f"    _ck_run({grid_0}, {grid_1}, {grid_2}, _get_stream(dev), _ck_func, _ck_packed, None, None, None{extra_run_args})"
        )
        if has_tracking:
            if len(track_positions) == 1:
                lines.append("    _st[0] = cur_ids")
                lines.append(f"    _st[1] = _wref(a_{track_positions[0]})")
            else:
                lines.append("    _st[0] = cur_ids")
                lines.append("    _st[1] = _cap_refs(args, _track_pos)")

        if handle is not None and selected_candidate is not None:
            ns["_handle"] = handle
            ns["_sel_cand"] = selected_candidate
            lines.append("    _handle._selected_tuning_candidate = _sel_cand")

        if has_outputs:
            lines.append(f"    return a_{first_output_pos}")
        else:
            lines.append("    return None")

        exec(compile("\n".join(lines), "<ninetoothed-triton-mono-ck>", "exec"), ns)
        mono_fn = ns["mono_fast"]
        mono_fn._ninetoothed_seed_track = seed_fn
        mono_fn._ninetoothed_alt_mono_box = alt_mono_box
        return mono_fn
    except Exception:  # noqa: BLE001
        return None


def _find_matching_ck_spec(root_ck_fn, sample_args):
    cur = root_ck_fn
    for _ in range(4):
        if cur is None:
            return None
        spec = getattr(cur, "_ninetoothed_ck_spec", None)
        if spec is not None:
            matched = True
            for kind, payload, is_tensor, is_aligned16 in spec["plan_descriptors"]:
                if kind == "positional" and is_tensor:
                    if not (0 <= payload < len(sample_args)):
                        matched = False
                        break
                    ptr = sample_args[payload].data_ptr()
                    if is_aligned16:
                        if ptr == 0 or (ptr & 15) != 0:
                            matched = False
                            break
                    elif (ptr & 15) == 0:
                        matched = False
                        break
            if matched:
                return spec
        alt_box = getattr(cur, "_ninetoothed_alt_ck_box", None)
        cur = alt_box[0] if alt_box is not None else None
    return None


def _register_or_chain_mono(
    mono_cache,
    mono_box,
    mono_key,
    fast_spec,
    root_ck_fn,
    contig_bytes,
    args,
    guard_id_box,
    *,
    force_box=None,
    c_sink_handle=None,
    selected_candidate=None,
    handle=None,
):
    from ninetoothed.backends.materializers._triton_fast_ext import (
        try_register_c_fast_plan,
    )

    def _try_c_register(ck_sp):
        if (
            c_sink_handle is not None
            and force_box is not None
            and ck_sp is not None
        ):
            try_register_c_fast_plan(
                c_sink_handle,
                plan_tag=mono_key,
                fast_spec=fast_spec,
                ck_spec=ck_sp,
                contig_bytes=contig_bytes,
                sample_args=args,
                guard_id_box=guard_id_box,
                force_box=force_box,
                is_strict_contiguous_fn=_is_strict_contiguous_layout,
                selected_candidate=selected_candidate,
            )

    head = mono_cache.get(mono_key)
    if head is False:
        return
    if head is None:
        ck_spec = _find_matching_ck_spec(root_ck_fn, args)
        compiled_mono = (
            _compile_monomorphic_ck_launcher(
                fast_spec,
                ck_spec,
                contig_bytes,
                args,
                guard_id_box,
                selected_candidate=selected_candidate,
                handle=handle,
            )
            if ck_spec is not None
            else None
        )
        if len(mono_cache) >= _DIRECT_PLAN_CACHE_SIZE:
            mono_cache.pop(next(iter(mono_cache)))
        mono_cache[mono_key] = compiled_mono if compiled_mono is not None else False
        if compiled_mono is not None:
            mono_box[0] = compiled_mono
            _try_c_register(ck_spec)
        return

    # `head` already exists for `mono_key`. If `mono_box[0]` was a different shape's
    # launcher, activate `head`; if `head` itself missed due to a new 16B alignment
    # combination, append up to 3 chained alignment variants on `_ninetoothed_alt_mono_box`.
    if mono_box[0] is not head:
        seed_fn = getattr(head, "_ninetoothed_seed_track", None)
        if seed_fn is not None:
            seed_fn(args)
        mono_box[0] = head
        ck_spec = _find_matching_ck_spec(root_ck_fn, args)
        if ck_spec is not None:
            _try_c_register(ck_spec)
        return

    tail = head
    depth = 0
    while depth < 3:
        alt_box = getattr(tail, "_ninetoothed_alt_mono_box", None)
        if alt_box is None:
            return
        if alt_box[0] is None:
            ck_spec = _find_matching_ck_spec(root_ck_fn, args)
            if ck_spec is None:
                return
            alt_mono = _compile_monomorphic_ck_launcher(
                fast_spec,
                ck_spec,
                contig_bytes,
                args,
                guard_id_box,
                selected_candidate=selected_candidate,
                handle=handle,
            )
            if alt_mono is not None:
                alt_box[0] = alt_mono
                _try_c_register(ck_spec)
            return
        tail = alt_box[0]
        depth += 1


def _capture_track_refs(args, track_positions):
    if len(track_positions) == 1:
        return (weakref.ref(args[track_positions[0]]),)
    return tuple(weakref.ref(args[pos]) for pos in track_positions)


def _track_refs_alive(refs):
    if not refs:
        return False
    if len(refs) == 1:
        return refs[0]() is not None
    return all(ref() is not None for ref in refs)


def _single_triton_runtime_launch(
    launch,
    compilation,
    validate_bindings=None,
    *,
    fast_preprocessor=None,
    fast_direct_safe=False,
):
    from ninetoothed.compiler.runtime import (
        _arm_prepared_runtime_launch,
        _empty_launch,
        _first_output,
        _public_values,
        _remember_verified_runtime_call,
        _runtime_call_identity,
        _two_tensor_call_identity,
    )

    active_identity = None
    active = None
    active_last_pos_id = None
    last_unprepared_identity = None
    last_unprepared_refs = ()
    last_fast_ids = None
    last_fast_refs = ()
    has_direct = getattr(launch, "_ninetoothed_has_direct", None)
    record_direct = getattr(launch, "_ninetoothed_record_direct", None)
    try_direct = getattr(launch, "_ninetoothed_try_direct", None)
    try_direct_fast = getattr(launch, "_ninetoothed_try_direct_fast", None)
    get_direct_call = getattr(launch, "_ninetoothed_get_direct_call", None)
    direct_check_enabled = record_direct is not None and try_direct is not None
    fast_raw = getattr(fast_preprocessor, "_ninetoothed_fast_raw", None)
    fast_ids_fn = getattr(fast_preprocessor, "_ninetoothed_fast_ids", None)
    fast_track_pos = getattr(
        fast_preprocessor, "_ninetoothed_track_positions", ()
    )
    fast_spec = getattr(fast_preprocessor, "_ninetoothed_fast_spec", None)
    use_fast_direct = (
        try_direct_fast is not None
        and fast_raw is not None
        and (fast_direct_safe or validate_bindings is None)
    )
    prepared_calls = {}
    _guard_id_box = [0]
    _mono_box = [None]
    _force_box = [False]
    _c_sink_box = [None]
    _c_reg_ids = set()
    _mono_cache = {}

    def _mark_c_reg_id(pid: int) -> None:
        if len(_c_reg_ids) > 64:
            _c_reg_ids.clear()
        _c_reg_ids.add(pid)

    def _maybe_c_register_prepared(prepared, args, kwargs):
        sink = _c_sink_box[0]
        pid = id(prepared)
        if (
            sink is None
            or kwargs
            or not use_fast_direct
            or fast_spec is None
            or prepared.cache_token is None
            or pid in _c_reg_ids
        ):
            return
        inv = prepared.invocation_plan
        if inv is None or getattr(inv, "requires_values", True) is not False:
            _mark_c_reg_id(pid)
            return
        ck_sp = _find_matching_ck_spec(getattr(inv, "call", None), args)
        if ck_sp is None:
            return
        _mark_c_reg_id(pid)
        raw_res = fast_raw(args, kwargs)
        if raw_res is not None:
            from ninetoothed.backends.materializers._triton_fast_ext import (
                try_register_c_fast_plan,
            )

            try_register_c_fast_plan(
                sink,
                plan_tag=raw_res[2],
                fast_spec=fast_spec,
                ck_spec=ck_sp,
                contig_bytes=raw_res[3],
                sample_args=args,
                guard_id_box=_guard_id_box,
                force_box=_force_box,
                is_strict_contiguous_fn=_is_strict_contiguous_layout,
            )

    def _sync_guard_id():
        if last_unprepared_refs:
            _guard_id_box[0] = -1
        elif not prepared_calls:
            _guard_id_box[0] = 0
        elif len(prepared_calls) == 1 and active_last_pos_id is not None:
            _guard_id_box[0] = active_last_pos_id
        else:
            _guard_id_box[0] = -1

    def evict(identity, token):
        nonlocal active, active_identity, active_last_pos_id
        cached = prepared_calls.get(identity)

        if cached is not None and cached.cache_token is token:
            prepared_calls.pop(identity, None)
            _c_reg_ids.discard(id(cached))

        if active is not None and active.cache_token is token:
            active = None
            active_identity = None
            active_last_pos_id = None
        _sync_guard_id()

    def activate(identity, prepared):
        nonlocal active, active_identity, active_last_pos_id
        active_identity = identity
        active = prepared
        if (
            prepared.guard.two_tensor_state is not None
            and isinstance(identity, tuple)
            and len(identity) == 4
            and identity[2] == 2
            and identity[3] == 0
        ):
            active_last_pos_id = identity[1]
        elif (
            isinstance(identity, tuple)
            and len(identity) >= 2
            and identity[0] == len(identity) - 1
        ):
            active_last_pos_id = identity[-1]
        else:
            active_last_pos_id = None
        _sync_guard_id()

    def remember(identity, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is not None:
            _remember_verified_runtime_call(prepared_calls, identity, prepared)
            activate(identity, prepared)

        return prepared

    def _maybe_record_cold(args, kwargs, prepared):
        nonlocal direct_check_enabled
        if not direct_check_enabled or prepared.empty:
            return
        inv = prepared.invocation_plan
        if inv is None or (getattr(inv, "requires_values", True) is not False):
            direct_check_enabled = False
            return
        key = _triton_specialization_key(compilation, args, kwargs)
        plan_key = (key, len(args), tuple(kwargs) if kwargs else ())
        record_direct(plan_key, args, kwargs, prepared)

    def verified(*args, **kwargs):
        nonlocal last_unprepared_identity, last_unprepared_refs
        nonlocal last_fast_ids, last_fast_refs
        force_prepare = False
        if _force_box[0]:
            _force_box[0] = False
            force_prepare = True
        elif not kwargs and not last_unprepared_refs:
            mf = _mono_box[0]
            if mf is not None:
                hit = mf(args)
                if hit is not _DIRECT_PLAN_MISS:
                    if hit is not _FORCE_PREPARE_SENTINEL:
                        return hit
                    force_prepare = True

        active_snapshot = active
        if not force_prepare and (active_snapshot is not None or prepared_calls):
            if not (
                active_snapshot is not None
                and not kwargs
                and args
                and active_last_pos_id is not None
                and id(args[-1]) != active_last_pos_id
                and len(prepared_calls) == 1
            ):
                active_identity_snapshot = active_identity
                call_key = (
                    active_snapshot.guard.call_key(args, kwargs)
                    if active_snapshot is not None
                    and active_snapshot.guard.two_tensor_state is not None
                    else None
                )
                identity = (
                    _two_tensor_call_identity(call_key)
                    if call_key is not None
                    else _runtime_call_identity(args, kwargs)
                )

                if (
                    active_snapshot is not None
                    and identity == active_identity_snapshot
                    and active_snapshot.matches(
                        args,
                        kwargs,
                        identity_verified=True,
                        call_key=call_key,
                    )
                ):
                    res = active_snapshot.invoker(
                        active_snapshot,
                        args,
                        kwargs,
                    )
                    _maybe_c_register_prepared(active_snapshot, args, kwargs)
                    return res

                cached = prepared_calls.pop(identity, None)

                if cached is not None:
                    if cached.matches(
                        args,
                        kwargs,
                        identity_verified=True,
                        call_key=call_key,
                    ):
                        prepared_calls[identity] = cached
                        activate(identity, cached)

                        res = cached.invoker(cached, args, kwargs)
                        _maybe_c_register_prepared(cached, args, kwargs)
                        return res
                    _sync_guard_id()

        if (
            not force_prepare
            and direct_check_enabled
            and has_direct is not None
            and has_direct()
            and fast_preprocessor is not None
            and not last_unprepared_refs
        ):
            if use_fast_direct:
                raw_res = fast_raw(args, kwargs)
                if raw_res is not None:
                    f_ids = fast_ids_fn(args)
                    if f_ids == last_fast_ids and _track_refs_alive(last_fast_refs):
                        last_fast_ids = None
                        last_fast_refs = ()
                        force_prepare = True
                    else:
                        plan_key = raw_res[2]
                        hit = try_direct_fast(plan_key, args)
                        if hit is not _DIRECT_PLAN_MISS:
                            if fast_track_pos:
                                last_fast_ids = f_ids
                                last_fast_refs = _capture_track_refs(
                                    args, fast_track_pos
                                )
                            if fast_spec is not None and get_direct_call is not None:
                                _register_or_chain_mono(
                                    _mono_cache,
                                    _mono_box,
                                    plan_key,
                                    fast_spec,
                                    get_direct_call(plan_key),
                                    raw_res[3],
                                    args,
                                    _guard_id_box,
                                    force_box=_force_box,
                                    c_sink_handle=_c_sink_box[0],
                                )
                            return hit
            else:
                fast_res = fast_preprocessor(args, kwargs)
                if fast_res is not None:
                    raw_identity = _runtime_call_identity(args, kwargs)
                    if (
                        raw_identity == last_fast_ids
                        and _track_refs_alive(last_fast_refs)
                    ):
                        last_fast_ids = None
                        last_fast_refs = ()
                        force_prepare = True
                    else:
                        key, fast_public = fast_res
                        plan_key = (key, len(args), ())
                        hit = try_direct(plan_key, args, kwargs, fast_public)
                        if hit is not _DIRECT_PLAN_MISS:
                            last_fast_ids = raw_identity
                            last_fast_refs = _plain_tensor_weakrefs(args, kwargs)
                            return hit

        raw_identity = _runtime_call_identity(args, kwargs)
        is_live_repeat = force_prepare or (
            raw_identity == last_unprepared_identity
            and bool(last_unprepared_refs)
            and all(ref() is not None for ref in last_unprepared_refs)
        )

        if (
            direct_check_enabled
            and has_direct is not None
            and has_direct()
            and not is_live_repeat
        ):
            public = _public_values(
                compilation.launch_abi,
                args,
                kwargs,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
            )

            if _empty_launch(compilation.launch_abi, public):
                if validate_bindings is not None:
                    validate_bindings(public)

                return _first_output(compilation.launch_abi, public)

            key = _triton_specialization_key(compilation, args, kwargs)
            plan_key = (key, len(args), tuple(kwargs) if kwargs else ())
            hit = try_direct(plan_key, args, kwargs, public)

            if hit is not _DIRECT_PLAN_MISS:
                last_fast_ids = None
                last_fast_refs = ()
                last_unprepared_identity = raw_identity
                last_unprepared_refs = _plain_tensor_weakrefs(args, kwargs)
                _sync_guard_id()
                return hit

            prepared = launch._ninetoothed_prepare(args, kwargs, public=public)
            record_direct(plan_key, args, kwargs, prepared)
        else:
            last_fast_ids = None
            last_fast_refs = ()
            last_unprepared_identity = None
            last_unprepared_refs = ()
            _sync_guard_id()
            prepared = launch._ninetoothed_prepare(args, kwargs)
            _maybe_record_cold(args, kwargs, prepared)

        cached_prepared = remember(
            _two_tensor_call_identity(prepared.guard.two_tensor_state)
            if prepared.guard.two_tensor_state is not None
            else raw_identity,
            prepared,
        )

        return prepared.invoker(
            cached_prepared or prepared,
            args,
            kwargs,
        )

    verified._ninetoothed_prepare = launch._ninetoothed_prepare
    verified._ninetoothed_invoke_prepared = launch._ninetoothed_invoke_prepared
    verified._ninetoothed_mono_box = _mono_box
    verified._ninetoothed_force_prepare_box = _force_box
    verified._ninetoothed_c_sink_box = _c_sink_box

    return verified


def _candidate_launch(compilation, launch, kernel, candidate, validate_bindings):
    from ninetoothed.compiler.runtime import _runtime_wrapper

    abi = compilation.launch_abi
    bindings = {binding.name: binding for binding in abi.kernel_args}
    meta_values = {
        str(bindings[name].source): value
        for name, value in dict(candidate.get("meta_parameters", {})).items()
    }
    private_meta = {
        f"_ninetoothed_{name.lower()}": value
        for name, value in dict(candidate.get("private_meta_parameters", {})).items()
    }
    function = functools.partial(
        launch,
        **private_meta,
        _ninetoothed_num_warps=int(candidate["num_warps"]),
        _ninetoothed_num_stages=int(candidate["num_stages"]),
    )

    wrapped = _runtime_wrapper(
        function,
        abi,
        specs=compilation.kernel.tensors,
        device_types=runtime_device_types(compilation),
        binding_overrides=meta_values,
        prepare_invocation=_triton_prepare_invocation(
            function, kernel, static_bake=True
        ),
        validate_bindings=validate_bindings,
    )

    return _attach_direct_dispatch(wrapped, abi, meta_values, validate_bindings)


def _triton_prepare_invocation(function, kernel, *, static_bake=False):
    from ninetoothed.compiler.runtime import (
        _is_cacheable_runtime_literal,
        _runtime_literal_key,
    )

    if kernel is None:
        return None

    target = getattr(function, "func", function)

    if not isinstance(target, types.FunctionType):
        return None

    kernel_names = tuple(
        name
        for name in target.__code__.co_names
        if target.__globals__.get(name) is kernel
    )

    if len(kernel_names) != 1:
        return None

    kernel_name = kernel_names[0]
    partial_args = getattr(function, "args", ())
    partial_keywords = getattr(function, "keywords", None) or {}

    @dataclass(frozen=True)
    class ValueRef:
        index: int

        def resolve(self, values, _args, _kwargs):
            return values[self.index]

    @dataclass(frozen=True)
    class CallRef:
        kind: str
        key: object

        def resolve(self, _values, args, kwargs):
            return args[self.key] if self.kind == "positional" else kwargs[self.key]

    @dataclass(frozen=True)
    class Literal:
        value: object

        def resolve(self, _values, _args, _kwargs):
            return self.value

    @dataclass(frozen=True)
    class BoundCall:
        function: object
        args: tuple
        kwargs: tuple

        def invoke(self, values, args, kwargs):
            self.function(
                *(value.resolve(values, args, kwargs) for value in self.args),
                **{
                    name: value.resolve(values, args, kwargs)
                    for name, value in self.kwargs
                },
            )

    @dataclass(frozen=True)
    class InvocationPlan:
        call: object
        requires_values: bool

        def __call__(self, values, args, kwargs):
            if self.requires_values:
                self.call.invoke(values, args, kwargs)
            else:
                self.call(args, kwargs)

    def plan_value(value, values, static_values, call_sources):
        for index, candidate in enumerate(values):
            if value is candidate:
                if call_sources is not None and call_sources[index] is not None:
                    return CallRef(*call_sources[index])

                return (
                    Literal(static_values[index])
                    if static_values is not None
                    else ValueRef(index)
                )

        if hasattr(value, "data_ptr") or (
            hasattr(value, "shape") and hasattr(value, "dtype")
        ):
            return None

        if _is_cacheable_runtime_literal(value):
            return Literal(value)

        return None

    def _supports_ck_fast_launch(grid_val):
        if (
            callable(grid_val)
            or not isinstance(grid_val, tuple)
            or not (1 <= len(grid_val) <= 3)
        ):
            return False
        if any(isinstance(g, bool) or not isinstance(g, int) or g <= 0 for g in grid_val):
            return False
        try:
            from triton.runtime.jit import JITFunction
        except ImportError:
            return False
        if not isinstance(kernel, JITFunction):
            return False
        run_code = getattr(getattr(kernel, "run", None), "__code__", None)
        co_names = getattr(run_code, "co_names", ())
        has_v33 = "device_caches" in co_names and "packed_metadata" in co_names
        has_v31 = (
            "cache" in co_names
            and "binder" in co_names
            and "packed_metadata" in co_names
        )
        return has_v33 or has_v31

    def _try_compile_ck_launcher(
        grid_val,
        planned_args,
        planned_kwargs,
        fallback_fn,
        sample_args,
        sample_kwargs,
    ):
        try:
            import torch
            from triton.runtime.driver import driver

            if getattr(kernel, "pre_run_hooks", None) or getattr(kernel, "debug", False):
                return None

            def _hook_has_callbacks(hook):
                if hook is None:
                    return False
                calls = getattr(hook, "calls", None)
                if isinstance(calls, list):
                    return bool(calls)
                return bool(hook)

            run_code = getattr(getattr(kernel, "run", None), "__code__", None)
            co_names = getattr(run_code, "co_names", ())
            is_v33 = "device_caches" in co_names and "packed_metadata" in co_names

            dev = driver.active.get_current_device()
            sample_resolved_args = tuple(
                v.resolve((), sample_args, sample_kwargs) for v in planned_args
            )
            sample_resolved_kwargs = {
                k: v.resolve((), sample_args, sample_kwargs) for k, v in planned_kwargs
            }

            knobs = None
            ck_cls = None
            non_constexpr_indices = None

            if is_v33:
                from triton import knobs as _triton_knobs
                from triton.runtime.jit import compute_cache_key

                knobs = _triton_knobs
                enter_hook_obj = knobs.runtime.launch_enter_hook
                exit_hook_obj = knobs.runtime.launch_exit_hook
                if (
                    knobs.runtime.debug
                    or knobs.compilation.instrumentation_mode
                    or _hook_has_callbacks(enter_hook_obj)
                    or _hook_has_callbacks(exit_hook_obj)
                ):
                    return None

                cache_entry = kernel.device_caches.get(dev)
                if not cache_entry or len(cache_entry) != 5:
                    return None
                kernel_cache, kernel_key_cache, _target, _backend, binder = cache_entry

                binder_kwargs = dict(sample_resolved_kwargs)
                binder_kwargs["debug"] = False
                binder_kwargs["instrumentation_mode"] = ""
                bound_args, specialization, options = binder(
                    *sample_resolved_args, **binder_kwargs
                )
                ck_key = compute_cache_key(kernel_key_cache, specialization, options)
                ck = kernel_cache.get(ck_key)
                expected_nc_vals = None
            else:
                ck_cls = getattr(kernel, "CompiledKernel", None)
                if ck_cls is None:
                    from triton.compiler import CompiledKernel as ck_cls
                enter_hook_obj = getattr(ck_cls, "launch_enter_hook", None)
                exit_hook_obj = getattr(ck_cls, "launch_exit_hook", None)
                if _hook_has_callbacks(enter_hook_obj) or _hook_has_callbacks(
                    exit_hook_obj
                ):
                    return None

                dev_cache = getattr(kernel, "cache", {}).get(dev)
                binder = getattr(kernel, "binder", None)
                if not dev_cache or binder is None:
                    return None

                binder_kwargs = dict(sample_resolved_kwargs)
                binder_kwargs["debug"] = getattr(kernel, "debug", None)
                bound_res = binder(*sample_resolved_args, **binder_kwargs)
                if not isinstance(bound_res, tuple) or len(bound_res) != 5:
                    return None
                (
                    bound_args,
                    sig_and_spec,
                    constexpr_vals,
                    expected_nc_vals,
                    excess_kwargs,
                ) = bound_res
                ck_key = "".join(sig_and_spec) + str((constexpr_vals, excess_kwargs))
                ck = dev_cache.get(ck_key)
                non_constexpr_indices = tuple(
                    int(idx) for idx in getattr(kernel, "non_constexpr_indices", ())
                )

            if ck is None or hasattr(ck, "result"):
                return None

            ck_run = getattr(ck, "run", None)
            ck_func = getattr(ck, "function", None)
            ck_packed = getattr(ck, "packed_metadata", None)
            if ck_run is None or ck_func is None or ck_packed is None:
                return None

            sig_names = tuple(
                getattr(kernel, "arg_names", None) or kernel.signature.parameters.keys()
            )
            if (
                tuple(bound_args.keys()) != sig_names
                or len(planned_args) > len(sig_names)
            ):
                return None
            kw_plan_map = dict(planned_kwargs)
            if any(name in kw_plan_map for name in sig_names[: len(planned_args)]):
                return None

            ordered_plan = []
            for idx, pname in enumerate(sig_names):
                if idx < len(planned_args):
                    p = planned_args[idx]
                elif pname in kw_plan_map:
                    p = kw_plan_map[pname]
                else:
                    p = Literal(bound_args[pname])
                resolved_val = p.resolve((), sample_args, sample_kwargs)
                bound_val = bound_args[pname]
                if isinstance(bound_val, torch.Tensor):
                    if resolved_val is not bound_val:
                        return None
                elif type(resolved_val) is not type(bound_val) or resolved_val != bound_val:
                    return None
                ordered_plan.append((p, bound_val))

            if not is_v33:
                if len(non_constexpr_indices) != len(expected_nc_vals):
                    return None
                for nc_pos, nc_idx in enumerate(non_constexpr_indices):
                    if not (0 <= nc_idx < len(ordered_plan)):
                        return None
                    plan_bval = ordered_plan[nc_idx][1]
                    exp_bval = expected_nc_vals[nc_pos]
                    if isinstance(exp_bval, torch.Tensor):
                        if plan_bval is not exp_bval:
                            return None
                    elif type(plan_bval) is not type(exp_bval) or plan_bval != exp_bval:
                        return None

            grid_0 = int(grid_val[0])
            grid_1 = int(grid_val[1]) if len(grid_val) > 1 else 1
            grid_2 = int(grid_val[2]) if len(grid_val) > 2 else 1

            launch_meta_fn = getattr(ck, "launch_metadata", None)
            if callable(launch_meta_fn) and not (
                is_v33 and isinstance(getattr(enter_hook_obj, "calls", None), list)
            ):
                sample_stream = driver.active.get_current_stream(dev)
                meta_args = (
                    tuple(bound_args.values()) if is_v33 else tuple(expected_nc_vals)
                )
                if launch_meta_fn(grid_val, sample_stream, *meta_args) is not None:
                    return None

            ns = {
                "_get_dev": driver.active.get_current_device,
                "_get_stream": driver.active.get_current_stream,
                "_kernel": kernel,
                "_ck_run": ck_run,
                "_ck_func": ck_func,
                "_ck_packed": ck_packed,
                "_exp_dev": dev,
                "_fallback": fallback_fn,
                "_Tensor": torch.Tensor,
                "_MISSING": object(),
                "_orig_enter_hook": enter_hook_obj,
                "_orig_exit_hook": exit_hook_obj,
            }
            outer_conds = [
                "dev == _exp_dev",
                "not _kernel.debug",
                "not _kernel.pre_run_hooks",
            ]
            if is_v33:
                ns["_knobs_rt"] = knobs.runtime
                ns["_knobs_comp"] = knobs.compilation
                hook_owner = "_knobs_rt"
            else:
                ns["_ck_cls"] = ck_cls
                hook_owner = "_ck_cls"

            enter_calls = getattr(enter_hook_obj, "calls", None)
            if isinstance(enter_calls, list):
                ns["_enter_calls"] = enter_calls
                outer_conds.append(
                    f"{hook_owner}.launch_enter_hook is _orig_enter_hook and not _enter_calls"
                )
            else:
                outer_conds.append(f"{hook_owner}.launch_enter_hook is None")

            exit_calls = getattr(exit_hook_obj, "calls", None)
            if isinstance(exit_calls, list):
                ns["_exit_calls"] = exit_calls
                outer_conds.append(
                    f"{hook_owner}.launch_exit_hook is _orig_exit_hook and not _exit_calls"
                )
            else:
                outer_conds.append(f"{hook_owner}.launch_exit_hook is None")

            if is_v33:
                outer_conds.extend(
                    (
                        "not _knobs_rt.debug",
                        "not _knobs_comp.instrumentation_mode",
                    )
                )

            used_globals = getattr(kernel, "used_global_vals", None) or {}
            for g_idx, ((g_name, _), (g_val, g_dict)) in enumerate(
                used_globals.items()
            ):
                ns[f"_gd_{g_idx}"] = g_dict
                ns[f"_gv_{g_idx}"] = g_val
                outer_conds.append(
                    f"_gd_{g_idx}.get({g_name!r}, _MISSING) == _gv_{g_idx}"
                )

            ck_base_ns = {k: v for k, v in ns.items() if k != "_fallback"}
            ck_outer_conds = tuple(outer_conds)
            plan_descriptors = []

            arg_bind_lines = []
            arg_guards = []
            call_arg_exprs = []

            for idx, (p, bound_val) in enumerate(ordered_plan):
                if isinstance(p, Literal):
                    plan_descriptors.append(("literal", p.value, False, None))
                    if p.value is None or type(p.value) in (int, bool):
                        call_arg_exprs.append(repr(p.value))
                    else:
                        lit_name = f"_lit_{idx}"
                        ns[lit_name] = p.value
                        call_arg_exprs.append(lit_name)
                elif isinstance(p, CallRef):
                    is_t_bval = isinstance(bound_val, torch.Tensor)
                    plan_descriptors.append(
                        (
                            p.kind,
                            p.key,
                            is_t_bval,
                            ((bound_val.data_ptr() & 15) == 0) if is_t_bval else None,
                        )
                    )
                    src_expr = (
                        f"_args[{p.key!r}]"
                        if p.kind == "positional"
                        else f"_kwargs[{p.key!r}]"
                    )
                    loc_name = f"v_{idx}"
                    arg_bind_lines.append(f"        {loc_name} = {src_expr}")
                    call_arg_exprs.append(loc_name)
                    if isinstance(bound_val, torch.Tensor):
                        ptr = bound_val.data_ptr()
                        if ptr == 0:
                            return None
                        dt_name = f"_dt_{idx}"
                        ns[dt_name] = bound_val.dtype
                        arg_bind_lines.append(f"        p_{idx} = {loc_name}.data_ptr()")
                        if (ptr & 15) == 0:
                            arg_guards.extend(
                                (
                                    f"type({loc_name}) is _Tensor",
                                    f"{loc_name}.dtype is {dt_name}",
                                    f"(p_{idx} & 15) == 0",
                                    f"p_{idx} != 0",
                                )
                            )
                        else:
                            arg_guards.extend(
                                (
                                    f"type({loc_name}) is _Tensor",
                                    f"{loc_name}.dtype is {dt_name}",
                                    f"(p_{idx} & 15) != 0",
                                )
                            )
                    elif bound_val is None:
                        arg_guards.append(f"{loc_name} is None")
                    elif type(bound_val) in (int, bool, float, str):
                        if type(bound_val) is float and bound_val != bound_val:
                            return None
                        st_name = f"_st_{idx}"
                        sv_name = f"_sv_{idx}"
                        ns[st_name] = type(bound_val)
                        ns[sv_name] = bound_val
                        arg_guards.extend(
                            (
                                f"type({loc_name}) is {st_name}",
                                f"{loc_name} == {sv_name}",
                            )
                        )
                    else:
                        return None
                else:
                    return None

            run_arg_exprs = (
                call_arg_exprs
                if is_v33
                else [call_arg_exprs[idx] for idx in non_constexpr_indices]
            )
            extra_run_args = (
                (", " + ", ".join(run_arg_exprs)) if run_arg_exprs else ""
            )

            lines = [
                "def fast_ck_invoke(_args, _kwargs):",
                "    dev = _get_dev()",
                f"    if {' and '.join(outer_conds)}:",
            ]
            lines.extend(arg_bind_lines)
            if arg_guards:
                lines.append(f"        if {' and '.join(arg_guards)}:")
                lines.append(
                    f"            _ck_run({grid_0}, {grid_1}, {grid_2}, _get_stream(dev), _ck_func, _ck_packed, None, None, None{extra_run_args})"
                )
                lines.append("            return")
            else:
                lines.append(
                    f"        _ck_run({grid_0}, {grid_1}, {grid_2}, _get_stream(dev), _ck_func, _ck_packed, None, None, None{extra_run_args})"
                )
                lines.append("        return")
            lines.append("    _fallback(_args, _kwargs)")
            exec(
                compile("\n".join(lines), "<ninetoothed-triton-ck-invoke>", "exec"),
                ns,
            )
            fast_ck_fn = ns["fast_ck_invoke"]
            fast_ck_fn._ninetoothed_ck_spec = {
                "is_v33": is_v33,
                "exp_dev": dev,
                "grid": (grid_0, grid_1, grid_2),
                "base_ns": ck_base_ns,
                "outer_conds": ck_outer_conds,
                "plan_descriptors": tuple(plan_descriptors),
                "non_constexpr_indices": non_constexpr_indices,
            }
            return fast_ck_fn
        except Exception:  # noqa: BLE001
            return None

    def build_direct_invocation(function, args, kwargs):
        namespace = {"_function": function}
        expressions = []

        def expression(value):
            if isinstance(value, CallRef):
                container = "_args" if value.kind == "positional" else "_kwargs"

                return f"{container}[{value.key!r}]"

            name = f"_value_{len(namespace)}"
            namespace[name] = value.value

            return name

        expressions.extend(expression(value) for value in args)
        expressions.extend(f"{name}={expression(value)}" for name, value in kwargs)
        source = (
            "def invoke(_args, _kwargs):\n    _function(" + ", ".join(expressions) + ")"
        )
        exec(compile(source, "<ninetoothed-triton-invocation>", "exec"), namespace)

        return namespace["invoke"]

    def prepare(values, static_values=None, call_sources=None):
        calls = []

        class KernelProxy:
            def __getitem__(self, grid):
                bound_kernel = kernel[grid]

                def capture(*args, **kwargs):
                    calls.append((bound_kernel, grid, args, kwargs))

                return capture

        globals_copy = dict(target.__globals__)
        globals_copy[kernel_name] = KernelProxy()
        dry_launch = types.FunctionType(
            target.__code__,
            globals_copy,
            target.__name__,
            target.__defaults__,
            target.__closure__,
        )
        dry_launch.__kwdefaults__ = target.__kwdefaults__
        functools.partial(
            dry_launch,
            *partial_args,
            **partial_keywords,
        )(*values)

        if len(calls) != 1:
            return None

        bound_kernel, grid_val, args, kwargs = calls[0]
        planned_args = tuple(
            plan_value(value, values, static_values, call_sources) for value in args
        )
        planned_kwargs = tuple(
            (
                name,
                plan_value(value, values, static_values, call_sources),
            )
            for name, value in kwargs.items()
        )

        if any(value is None for value in planned_args) or any(
            value is None for _name, value in planned_kwargs
        ):
            return None

        planned_call = BoundCall(bound_kernel, planned_args, planned_kwargs)

        requires_values = any(
            isinstance(value, ValueRef) for value in planned_args
        ) or any(isinstance(value, ValueRef) for _name, value in planned_kwargs)

        if requires_values:
            return InvocationPlan(planned_call, True)

        direct_call = build_direct_invocation(
            planned_call.function,
            planned_call.args,
            planned_call.kwargs,
        )

        if not _supports_ck_fast_launch(grid_val):
            return InvocationPlan(direct_call, False)

        def make_promoting_fallback(depth):
            if depth >= 4:
                return direct_call, None
            alt_ck_box = [None]
            attempts = [0]

            def fallback_and_promote(_args, _kwargs):
                nxt = alt_ck_box[0]
                if nxt is not None:
                    return nxt(_args, _kwargs)
                direct_call(_args, _kwargs)
                if attempts[0] >= 4:
                    return
                attempts[0] += 1
                next_fb, next_box = make_promoting_fallback(depth + 1)
                promoted = _try_compile_ck_launcher(
                    grid_val,
                    planned_call.args,
                    planned_call.kwargs,
                    next_fb,
                    _args,
                    _kwargs,
                )
                if promoted is not None:
                    promoted._ninetoothed_alt_ck_box = next_box
                    alt_ck_box[0] = promoted

            return fallback_and_promote, alt_ck_box

        plan_box = [None]

        def promote_on_first_call(_args, _kwargs):
            direct_call(_args, _kwargs)
            fb_fn, alt_ck_box = make_promoting_fallback(1)
            promoted = _try_compile_ck_launcher(
                grid_val,
                planned_call.args,
                planned_call.kwargs,
                fb_fn,
                _args,
                _kwargs,
            )
            if promoted is not None:
                promoted._ninetoothed_alt_ck_box = alt_ck_box
                target_call = promoted
            else:
                target_call = direct_call
            if plan_box[0] is not None:
                object.__setattr__(plan_box[0], "call", target_call)

        plan = InvocationPlan(promote_on_first_call, False)
        plan_box[0] = plan
        return plan

    # ---- Static call-shape baking ------------------------------------------
    # `prepare` above is a dry run of the generated launch wrapper followed by a
    # fresh code generation of the invocation function.  Both are pure functions
    # of the *static call shape*:
    #   * how many resolved values the binding plan produced,
    #   * the static literal values bound to the kernel arguments (sizes, strides,
    #     compile-time metas - tensor slots are None),
    #   * which public argument each tensor value came from (positional / keyword).
    # A kernel called repeatedly on one fixed shape (a warmup/repeat benchmark
    # loop) reproduces that shape on every call, yet the dry run and the
    # `compile()` of the invocation source were redone each time.  Bake the plan
    # once for the first shape seen and reuse it only while the shape stays
    # identical; any other shape re-bakes from scratch, and a failed bake is
    # never remembered (so the un-baked behaviour, including `None`, is intact).
    baked = {"shape": None, "plan": None}

    def _bake_shape(values, static_values, call_sources):
        if static_values is None or call_sources is None:
            return None

        # Tensor slots in `static_values` are None, so record their full
        # observable structure here too: the dry run sees the resolved
        # (flattened) views and direct invocation must match by layout.
        # Static literals use typed representation-aware keys so e.g. True and
        # 1, or 1 and 1.0, cannot reuse one another's baked plan.  Any metadata
        # that cannot be inspected safely disables baking for this call.
        try:
            resolved = []
            for value in values:
                shape = getattr(value, "shape", None)
                dtype = getattr(value, "dtype", None)
                if shape is not None and dtype is not None:
                    stride = getattr(value, "stride", None)
                    stride = tuple(stride()) if callable(stride) else None
                    resolved.append(
                        (
                            type(value),
                            tuple(shape),
                            stride,
                            dtype,
                            getattr(value, "device", None),
                        )
                    )
                else:
                    resolved.append((type(value), _runtime_literal_key(value)))

            static_key = tuple(
                (type(value), _runtime_literal_key(value)) for value in static_values
            )
        except Exception:  # noqa: BLE001
            return None

        return (len(values), static_key, call_sources, tuple(resolved))

    def prepare_static(values, static_values=None, call_sources=None):
        shape = _bake_shape(values, static_values, call_sources)

        if shape is not None and shape == baked["shape"]:
            return baked["plan"]

        plan = prepare(values, static_values, call_sources)

        if shape is not None and plan is not None:
            baked["shape"] = shape
            baked["plan"] = plan

        return plan

    # Static bake is opt-in for candidate wrappers owned by the tuned launch
    # path.  On Iluvatar it consistently saves ~10% on tuned pointwise ``_out``
    # kernels and ~10% on addmm, but single-candidate kernels can regress
    # (measured: layer_norm 105.9 -> 113.0 us), so those keep the original
    # per-call preparation path unchanged.
    return prepare_static if static_bake else prepare


def _runtime_alias_signature(abi, public):
    from ninetoothed.compiler.runtime import _binding_value

    output_names = set(abi.outputs)
    physical_tensors = {}
    aliases = []

    for binding in abi.kernel_args:
        if binding.source not in public or binding.kind not in {
            "tensor",
            "scalar",
            "constexpr",
            "jagged_values",
            "jagged_offsets",
        }:
            continue

        value = _binding_value(binding, public)

        if binding.kind in {"scalar", "constexpr"} and not all(
            hasattr(value, attribute) for attribute in ("data_ptr", "shape", "stride")
        ):
            continue

        identity = (binding.source, binding.kind)
        access = binding.access or (
            "read"
            if binding.kind in {"scalar", "constexpr", "jagged_offsets"}
            else "read_write"
            if binding.source in output_names
            else "read"
        )
        previous = physical_tensors.get(identity)

        if previous is not None and previous[2] != access:
            access = "read_write"

        physical_tensors[identity] = (
            *identity,
            access,
            value,
            tensor_memory_span(value),
        )

    writers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"write", "read_write"}
    )
    readers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"read", "read_write"}
    )

    for writer_name, writer_kind, _access, writer, writer_span in writers:
        for reader_name, reader_kind, _access, reader, reader_span in readers:
            overlaps = writer is reader

            if not overlaps:
                overlaps = memory_spans_overlap(writer_span, reader_span)

            if overlaps:
                aliases.append((writer_name, writer_kind, reader_name, reader_kind))

    return tuple(aliases)


def _tuned_runtime_launch(
    tuner,
    candidates_by_launch,
    handle,
    compilation,
    validate_bindings=None,
    *,
    fast_preprocessor=None,
    fast_direct_safe=False,
):
    from ninetoothed.compiler.runtime import (
        _arm_prepared_runtime_launch,
        _empty_launch,
        _first_output,
        _public_values,
        _remember_verified_runtime_call,
        _runtime_call_identity,
    )

    active_identity = None
    active = None
    active_last_pos_id = None
    last_unprepared_identity = None
    last_unprepared_refs = ()
    last_fast_ids = None
    last_fast_refs = ()
    peek_best_fn = getattr(tuner, "peek_best", None)
    if not callable(peek_best_fn):
        peek_best_fn = None
    best_func_dict = getattr(tuner, "_best_func", None)
    use_best_dict = isinstance(best_func_dict, dict) and peek_best_fn is not None
    try_fast_by_cand = {
        cand: getattr(cand, "_ninetoothed_try_direct_fast", None)
        for cand in candidates_by_launch
    }
    get_direct_call_by_cand = {
        cand: getattr(cand, "_ninetoothed_get_direct_call", None)
        for cand in candidates_by_launch
    }
    fast_raw = getattr(fast_preprocessor, "_ninetoothed_fast_raw", None)
    fast_ids_fn = getattr(fast_preprocessor, "_ninetoothed_fast_ids", None)
    fast_track_pos = getattr(
        fast_preprocessor, "_ninetoothed_track_positions", ()
    )
    fast_spec = getattr(fast_preprocessor, "_ninetoothed_fast_spec", None)
    use_fast_direct = fast_raw is not None and (
        fast_direct_safe or validate_bindings is None
    )
    prepared_calls = {}
    _guard_id_box = [0]
    _mono_box = [None]
    _force_box = [False]
    _c_sink_box = [None]
    _c_reg_ids = set()
    _mono_cache = {}

    def _mark_c_reg_id(pid: int) -> None:
        if len(_c_reg_ids) > 64:
            _c_reg_ids.clear()
        _c_reg_ids.add(pid)

    def _maybe_c_register_tuned_entry(entry, args, kwargs):
        sink = _c_sink_box[0]
        if (
            sink is None
            or kwargs
            or not use_fast_direct
            or fast_spec is None
        ):
            return
        sel_key, selected_fn, prepared = entry
        if sel_key[1]:
            return
        pid = id(prepared)
        if prepared.cache_token is None or pid in _c_reg_ids:
            return
        inv = prepared.invocation_plan
        if inv is None or getattr(inv, "requires_values", True) is not False:
            _mark_c_reg_id(pid)
            return
        ck_sp = _find_matching_ck_spec(getattr(inv, "call", None), args)
        if ck_sp is None:
            return
        _mark_c_reg_id(pid)
        raw_res = fast_raw(args, kwargs)
        if raw_res is not None:
            from ninetoothed.backends.materializers._triton_fast_ext import (
                try_register_c_fast_plan,
            )

            try_register_c_fast_plan(
                sink,
                plan_tag=(selected_fn, raw_res[2]),
                fast_spec=fast_spec,
                ck_spec=ck_sp,
                contig_bytes=raw_res[3],
                sample_args=args,
                guard_id_box=_guard_id_box,
                force_box=_force_box,
                is_strict_contiguous_fn=_is_strict_contiguous_layout,
                selected_candidate=candidates_by_launch.get(selected_fn),
            )

    def _sync_guard_id():
        if last_unprepared_refs:
            _guard_id_box[0] = -1
        elif not prepared_calls:
            _guard_id_box[0] = 0
        elif len(prepared_calls) == 1 and active_last_pos_id is not None:
            _guard_id_box[0] = active_last_pos_id
        else:
            _guard_id_box[0] = -1

    def evict(identity, token):
        nonlocal active, active_identity, active_last_pos_id
        cached = prepared_calls.get(identity)

        if cached is not None and cached[2].cache_token is token:
            prepared_calls.pop(identity, None)
            _c_reg_ids.discard(id(cached[2]))

        if active is not None and active[2].cache_token is token:
            active = None
            active_identity = None
            active_last_pos_id = None
        _sync_guard_id()

    def activate(identity, entry):
        nonlocal active, active_identity, active_last_pos_id
        active_identity = identity
        active = entry
        active_last_pos_id = (
            identity[-1]
            if isinstance(identity, tuple)
            and len(identity) >= 2
            and identity[0] == len(identity) - 1
            else None
        )
        _sync_guard_id()
        record(entry[1])

    def record(selected):
        handle._selected_tuning_candidate = candidates_by_launch[selected]

    def remember(identity, selection_key, selected, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is None:
            return None

        entry = (selection_key, selected, prepared)
        _remember_verified_runtime_call(prepared_calls, identity, entry)
        activate(identity, entry)

        return prepared

    def remember_best_effort(identity, selection_key, selected, prepared):
        try:
            return remember(identity, selection_key, selected, prepared)
        except TypeError:
            return None

    def launch(*args, **kwargs):
        nonlocal last_unprepared_identity, last_unprepared_refs
        nonlocal last_fast_ids, last_fast_refs
        force_prepare = False
        if _force_box[0]:
            _force_box[0] = False
            force_prepare = True
        elif not kwargs and not last_unprepared_refs:
            mf = _mono_box[0]
            if mf is not None:
                hit = mf(args)
                if hit is not _DIRECT_PLAN_MISS:
                    if hit is not _FORCE_PREPARE_SENTINEL:
                        return hit
                    force_prepare = True

        active_snapshot = active
        cached = None
        identity = None

        if not force_prepare and (active_snapshot is not None or prepared_calls):
            if not (
                active_snapshot is not None
                and not kwargs
                and args
                and active_last_pos_id is not None
                and id(args[-1]) != active_last_pos_id
                and len(prepared_calls) == 1
            ):
                active_identity_snapshot = active_identity
                identity = _runtime_call_identity(args, kwargs)

                if (
                    active_snapshot is not None
                    and identity == active_identity_snapshot
                    and active_snapshot[2].matches(
                        args,
                        kwargs,
                        identity_verified=True,
                    )
                ):
                    res = active_snapshot[1]._ninetoothed_invoke_prepared(
                        active_snapshot[2],
                        args,
                        kwargs,
                    )
                    _maybe_c_register_tuned_entry(active_snapshot, args, kwargs)
                    return res

                cached = prepared_calls.pop(identity, None)

                if cached is not None:
                    if cached[2].matches(
                        args,
                        kwargs,
                        identity_verified=True,
                    ):
                        prepared_calls[identity] = cached
                        activate(identity, cached)

                        res = cached[1]._ninetoothed_invoke_prepared(
                            cached[2], args, kwargs
                        )
                        _maybe_c_register_tuned_entry(cached, args, kwargs)
                        return res
                    _sync_guard_id()

        if (
            not force_prepare
            and fast_preprocessor is not None
            and peek_best_fn is not None
            and not last_unprepared_refs
        ):
            if use_fast_direct:
                raw_res = fast_raw(args, kwargs)
                if raw_res is not None:
                    fast_selected = (
                        best_func_dict.get(raw_res[0])
                        if use_best_dict
                        else peek_best_fn(raw_res[0])
                    )
                    if fast_selected is not None:
                        f_ids = fast_ids_fn(args)
                        if f_ids == last_fast_ids and _track_refs_alive(last_fast_refs):
                            last_fast_ids = None
                            last_fast_refs = ()
                            force_prepare = True
                        else:
                            plan_key = raw_res[2]
                            try_fast = try_fast_by_cand.get(fast_selected)
                            if try_fast is not None:
                                hit = try_fast(plan_key, args)
                            else:
                                try_d = getattr(
                                    fast_selected, "_ninetoothed_try_direct", None
                                )
                                hit = (
                                    try_d(plan_key, args, kwargs, raw_res[1])
                                    if try_d is not None
                                    else _DIRECT_PLAN_MISS
                                )
                            if hit is not _DIRECT_PLAN_MISS:
                                if fast_track_pos:
                                    last_fast_ids = f_ids
                                    last_fast_refs = _capture_track_refs(
                                        args, fast_track_pos
                                    )
                                sel_cand_meta = candidates_by_launch[fast_selected]
                                handle._selected_tuning_candidate = sel_cand_meta
                                if try_fast is not None and fast_spec is not None:
                                    get_dc = get_direct_call_by_cand.get(
                                        fast_selected
                                    )
                                    _register_or_chain_mono(
                                        _mono_cache,
                                        _mono_box,
                                        (fast_selected, plan_key),
                                        fast_spec,
                                        get_dc(plan_key) if get_dc is not None else None,
                                        raw_res[3],
                                        args,
                                        _guard_id_box,
                                        force_box=_force_box,
                                        c_sink_handle=_c_sink_box[0],
                                        selected_candidate=sel_cand_meta,
                                        handle=handle,
                                    )
                                return hit
            else:
                fast_res = fast_preprocessor(args, kwargs)
                if fast_res is not None:
                    fast_key, fast_public = fast_res
                    fast_selected = peek_best_fn(fast_key)
                    if fast_selected is not None:
                        if identity is None:
                            identity = _runtime_call_identity(args, kwargs)
                        if identity == last_fast_ids and _track_refs_alive(
                            last_fast_refs
                        ):
                            last_fast_ids = None
                            last_fast_refs = ()
                            force_prepare = True
                        else:
                            try_direct = getattr(
                                fast_selected, "_ninetoothed_try_direct", None
                            )
                            if try_direct is not None:
                                hit = try_direct(
                                    (fast_key, len(args), ()),
                                    args,
                                    kwargs,
                                    fast_public,
                                )
                                if hit is not _DIRECT_PLAN_MISS:
                                    last_fast_ids = identity
                                    last_fast_refs = _plain_tensor_weakrefs(
                                        args, kwargs
                                    )
                                    record(fast_selected)
                                    return hit

        if identity is None:
            identity = _runtime_call_identity(args, kwargs)

        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if _empty_launch(compilation.launch_abi, public):
            if validate_bindings is not None:
                validate_bindings(public)

            return _first_output(compilation.launch_abi, public)

        key = tuner._make_arg_key(args, kwargs)
        alias_signature = _runtime_alias_signature(compilation.launch_abi, public)
        selection_key = (key, alias_signature)
        selected = next(
            (
                entry[1]
                for entry in reversed(tuple(prepared_calls.values()))
                if entry[0] == selection_key
            ),
            None,
        )

        if selected is None and cached is not None and cached[0] == selection_key:
            selected = cached[1]

        if selected is None and alias_signature:
            selected = tuner._funcs[0]

            try:
                prepared = selected._ninetoothed_prepare(
                    args,
                    kwargs,
                    public=public,
                )
            except Exception:  # noqa: BLE001
                result = selected(*args, **kwargs)
            else:
                result = selected._ninetoothed_invoke_prepared(
                    prepared,
                    args,
                    kwargs,
                )
                remember_best_effort(
                    identity,
                    selection_key,
                    selected,
                    prepared,
                )

            record(selected)

            return result

        if selected is None and not alias_signature and peek_best_fn is not None:
            selected = peek_best_fn(key)

        plan_key = (key, len(args), tuple(kwargs) if kwargs else ())

        if selected is None:
            result = tuner(*args, **kwargs)
            selected = tuner._best_func[key]
            record(selected)

            try:
                prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
            except Exception:  # noqa: BLE001
                return result

            if not alias_signature:
                record_direct = getattr(selected, "_ninetoothed_record_direct", None)
                if record_direct is not None:
                    record_direct(plan_key, args, kwargs, prepared)

            rem = remember_best_effort(identity, selection_key, selected, prepared)
            if rem is not None and not alias_signature:
                _maybe_c_register_tuned_entry(
                    (selection_key, selected, rem), args, kwargs
                )

            return result

        is_live_repeat = force_prepare or (
            identity == last_unprepared_identity
            and bool(last_unprepared_refs)
            and all(ref() is not None for ref in last_unprepared_refs)
        )

        if not alias_signature and not is_live_repeat:
            try_direct = getattr(selected, "_ninetoothed_try_direct", None)
            if try_direct is not None:
                hit = try_direct(plan_key, args, kwargs, public)
                if hit is not _DIRECT_PLAN_MISS:
                    last_fast_ids = None
                    last_fast_refs = ()
                    last_unprepared_identity = identity
                    last_unprepared_refs = _plain_tensor_weakrefs(args, kwargs)
                    _sync_guard_id()
                    record(selected)
                    return hit

        last_fast_ids = None
        last_fast_refs = ()
        last_unprepared_identity = None
        last_unprepared_refs = ()
        _sync_guard_id()

        try:
            prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
        except Exception:  # noqa: BLE001
            result = selected(*args, **kwargs)
            record(selected)

            return result

        if not alias_signature:
            record_direct = getattr(selected, "_ninetoothed_record_direct", None)
            if record_direct is not None:
                record_direct(plan_key, args, kwargs, prepared)

        result = selected._ninetoothed_invoke_prepared(
            prepared,
            args,
            kwargs,
        )
        record(selected)
        rem = remember_best_effort(identity, selection_key, selected, prepared)
        if rem is not None and not alias_signature:
            _maybe_c_register_tuned_entry(
                (selection_key, selected, rem), args, kwargs
            )

        return result

    launch._ninetoothed_mono_box = _mono_box
    launch._ninetoothed_force_prepare_box = _force_box
    launch._ninetoothed_c_sink_box = _c_sink_box

    return launch


def _triton_specialization_key(compilation, args, kwargs):
    from ninetoothed.auto_tuner import AutoTuner

    public = dict(zip(compilation.launch_abi.public_args, args))
    public.update(kwargs)
    scalar_values = []

    for binding in compilation.launch_abi.kernel_args:
        if (
            binding.kind not in {"scalar", "constexpr", "meta"}
            or binding.source not in public
        ):
            continue

        value = public[binding.source]
        shape = getattr(value, "shape", None)

        if shape is not None and not tuple(shape) and hasattr(value, "item"):
            value = value.item()

        scalar_values.append((binding.source, type(value).__name__, repr(value)))

    base = AutoTuner._make_arg_key(args, kwargs)

    return f"{base}, specialization={tuple(scalar_values)!r}"


def _runtime_validator(compilation, validate_bindings):
    from ninetoothed.compiler.runtime import _public_values

    def validate(args, kwargs):
        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if validate_bindings is not None:
            validate_bindings(public)

    return validate


def _runtime_binding_validator(compilation):
    validators = tuple(
        validator
        for validator in (
            _runtime_vector_validator(compilation),
            build_layout_transfer_validator(
                getattr(compilation.artifact, "metadata", {}),
                compilation.launch_abi,
            ),
        )
        if validator is not None
    )

    if not validators:
        return None

    def validate(public):
        for validator in validators:
            validator(public)

    return validate


def _runtime_vector_validator(compilation):
    metadata = getattr(compilation.artifact, "metadata", {})
    limit = metadata.get("vector_numel_limit")
    schedule = metadata.get("ssa_schedule", {})
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector":
        return None

    import sympy

    extent_expression = sympy.sympify(str(reduction["extent"]))
    program_constraints = tuple(
        (
            tuple(sympy.sympify(str(value)) for value in actual),
            tuple(sympy.sympify(str(value)) for value in expected),
        )
        for actual, expected in reduction.get("program_constraints", ())
    )
    expressions = (
        extent_expression,
        *(
            expression
            for constraint in program_constraints
            for shape in constraint
            for expression in shape
        ),
    )
    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}

    try:
        symbols = tuple(
            (symbol, bindings[str(symbol)])
            for symbol in sorted(
                set().union(*(expression.free_symbols for expression in expressions)),
                key=str,
            )
        )
    except KeyError as exc:
        raise ValueError(
            f"Triton reduction extent references unknown symbol `{exc.args[0]}`."
        ) from exc

    from ninetoothed.compiler.runtime import _binding_value

    last_values = None

    def validate(public):
        nonlocal last_values
        values = tuple(_binding_value(binding, public) for _symbol, binding in symbols)

        if values == last_values:
            return

        substitutions = {
            symbol: value for (symbol, _binding), value in zip(symbols, values)
        }

        def resolve(expression):
            resolved = expression.subs(substitutions)

            if resolved.free_symbols:
                names = ", ".join(sorted(map(str, resolved.free_symbols)))
                raise ValueError(f"Unresolved Triton row-vector symbols: {names}.")
            return int(resolved)

        extent = resolve(extent_expression)

        if limit is not None and extent > limit:
            block = 1 << (extent - 1).bit_length()
            raise ValueError(
                f"Triton row-vector reduction extent {extent} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )

        for actual, expected in program_constraints:
            actual_total = 1
            expected_total = 1

            for expression in actual:
                actual_total *= resolve(expression)

            for expression in expected:
                expected_total *= resolve(expression)

            if actual_total != expected_total:
                raise ValueError(
                    "Triton row-vector reduction operand and output program "
                    "domains do not match; separate kernels are required."
                )

        last_values = values

    return validate


def _aot_materialize(compilation, *, output_dir):
    from ninetoothed.compiler.runtime import Handle, _publish_library

    compilation = _select_aot_candidate(compilation)
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    cache_library = artifact_directory(cache_key) / f"{artifact.kernel_name}.triton.so"

    with cache_lock(cache_library):
        _ensure_aot_library(compilation, source, cache_library)

        write_manifest(
            cache_library.with_suffix(".manifest.json"),
            _triton_aot_manifest(compilation, cache_key, source, cache_library),
        )

    library_path = _publish_library(
        cache_library,
        output_dir,
        f"{artifact.kernel_name}.triton.so",
    )
    _, function, enter, leave = _load_aot_exports(
        library_path,
        artifact.kernel_name,
    )
    wrapped = _aot_wrapper(
        function,
        enter,
        leave,
        compilation.launch_abi,
        compilation.kernel.tensors,
        validate_bindings=build_layout_transfer_validator(
            getattr(artifact, "metadata", {}),
            compilation.launch_abi,
        ),
    )
    handle = Handle(compilation, function, wrapped, source, library_path)
    write_manifest(
        handle._built_artifact.manifest_path,
        _triton_aot_manifest(compilation, cache_key, source, library_path),
    )

    return handle


def _select_aot_candidate(compilation):
    launch_plan = getattr(compilation, "launch_plan", None)

    if launch_plan is None:
        return compilation

    candidates = tuple(launch_plan.tuning_candidates)

    if len(candidates) <= 1:
        return compilation

    metadata = getattr(compilation.artifact, "metadata", {})

    if not metadata.get("layout_transfer"):
        raise ValueError(
            "Triton AOT accepts one launch configuration; use build() to "
            "benchmark and package multiple explicit configurations."
        )

    return replace(
        compilation,
        launch_plan=replace(
            compilation.launch_plan,
            tuning_candidates=(candidates[0],),
        ),
    )


def _ensure_aot_library(compilation, source: Path, library: Path) -> None:
    manifest = read_manifest(library.with_suffix(".manifest.json"))
    schema = None if manifest is None else manifest.get("triton_aot_launcher_schema")

    if (
        not library.is_file()
        or schema != _TRITON_AOT_LAUNCHER_SCHEMA
        or _cpp_source_bundle(library) is None
    ):
        _compile_aot_library(compilation, source, library)


def _triton_aot_manifest(compilation, cache_key, source, library):
    from ninetoothed.compiler.runtime import _built_manifest

    return dict(_built_manifest(compilation, cache_key, source, library)) | {
        "triton_aot_launcher_schema": _TRITON_AOT_LAUNCHER_SCHEMA,
    }


def _load_aot_exports(library_path, kernel_name):
    library = ctypes.CDLL(str(library_path))
    function = getattr(library, f"{kernel_name}_kernel_default")

    try:
        enter = library.ninetoothed_triton_enter
        leave = library.ninetoothed_triton_leave
    except AttributeError as exc:
        raise RuntimeError(
            "Triton AOT artifact is missing the CUDA context guard exports; "
            "rebuild the artifact with the current NineToothed version."
        ) from exc

    function.restype = ctypes.c_int
    enter.argtypes = []
    enter.restype = ctypes.c_int
    leave.argtypes = []
    leave.restype = None

    return library, function, enter, leave


def _compile_aot_library(compilation, source: Path, library: Path) -> None:
    _ensure_c_compiler()
    artifact = compilation.artifact
    kernel_name = f"{artifact.kernel_name}_kernel"
    signature = _compile_signature(compilation)
    grid = _compile_grid(compilation)
    num_warps, num_stages = _compile_schedule(compilation)
    library.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    environment["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)

    with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
        temporary = Path(temporary_dir)
        compiled = temporary / "compiled"
        linked = temporary / "linked"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.compile",
                str(source),
                "--kernel-name",
                kernel_name,
                "--signature",
                signature,
                "--grid",
                grid,
                "--num-warps",
                str(num_warps),
                "--num-stages",
                str(num_stages),
                "--out-name",
                kernel_name,
                "--out-path",
                str(compiled),
            ],
            check=True,
            env=environment,
        )
        headers = tuple(temporary.glob("compiled.*.h"))
        sources = tuple(temporary.glob("compiled.*.c"))

        if not headers or not sources:
            raise RuntimeError("Triton AOT compiler did not produce C artifacts.")

        kernel_names = _triton_aot_kernel_names(sources)
        context_guard = temporary / "ninetoothed_triton_context_guard.cu"
        context_guard.write_text(
            _triton_context_guard_source(kernel_names),
            encoding="utf-8",
        )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.link",
                *(str(path) for path in headers),
                "--out",
                str(linked),
            ],
            check=True,
            env=environment,
        )
        output = temporary / library.name
        subprocess.run(
            [
                find_nvcc(),
                "-shared",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-Xcompiler",
                "-pthread",
                "-O3",
                *(str(path) for path in sources),
                str(linked.with_suffix(".c")),
                str(context_guard),
                "-lcuda",
                "-Xlinker",
                "-z",
                "-Xlinker",
                "defs",
                "-o",
                str(output),
            ],
            check=True,
        )
        os.replace(output, library)
        _write_cpp_sources(compilation, sources, linked, context_guard, library)


def _write_cpp_sources(compilation, sources, linked, context_guard, library):
    name = compilation.artifact.kernel_name
    enter = f"{name}_triton_enter"
    leave = f"{name}_triton_leave"
    files = {
        f"{name}.triton.{path.stem}.cpp": (
            '#include <cstdlib>\n#include <cuda.h>\nextern "C" {\n'
            + path.read_text(encoding="utf-8")
            + "\n}\n"
        )
        for path in (*sources, linked.with_suffix(".c"))
    }
    guard = context_guard.read_text(encoding="utf-8")
    guard = guard.replace("ninetoothed_triton_enter", enter)
    guard = guard.replace("ninetoothed_triton_leave", leave)
    files[f"{name}.triton.launch.cpp"] = guard
    write_manifest(library.with_suffix(".sources.json"), files)


def _cpp_source_bundle(library):
    sources = read_manifest(library.with_suffix(".sources.json"))

    if not sources or not all(
        Path(name).name == name and isinstance(source, str)
        for name, source in sources.items()
    ):
        return None

    if not all(
        any(name.endswith(suffix) for name in sources)
        for suffix in (".triton.launch.cpp", ".triton.linked.cpp")
    ):
        return None
    return sources


def publish_cpp_sources(compilation, output_dir):
    """Publish standalone sources for a concrete Triton build variant."""
    from ninetoothed.backends.materializers.cpp import wrapper_source, write_header

    name = compilation.artifact.kernel_name
    library = (
        artifact_directory(compilation_cache_key(compilation)) / f"{name}.triton.so"
    )
    output_dir = Path(output_dir)
    sources = _cpp_source_bundle(library)

    if sources is None:
        raise RuntimeError("Triton AOT artifact is missing its C++ sources.")

    sources = dict(sources)
    sources[f"{name}.triton.launch.cpp"] += wrapper_source(
        compilation, f"{name}_triton_enter", f"{name}_triton_leave"
    )
    write_header(output_dir)

    for filename, source in sources.items():
        atomic_write_bytes(output_dir / filename, source.encode("utf-8"))


def _triton_aot_kernel_names(sources: tuple[Path, ...]) -> tuple[str, ...]:
    """Return low-level kernels with matching module, function, and loader symbols."""
    if not sources:
        raise ValueError("Unsupported Triton AOT source format: no C sources found.")

    kernel_names = []

    for source in sources:
        text = source.read_text(encoding="utf-8")
        modules = _TRITON_MODULE_PATTERN.findall(text)
        functions = _TRITON_FUNCTION_PATTERN.findall(text)
        loaders = _TRITON_LOADER_PATTERN.findall(text)
        module_names = set(modules)

        if (
            not modules
            or len(modules) != len(module_names)
            or len(functions) != len(set(functions))
            or len(loaders) != len(set(loaders))
            or module_names != set(functions)
            or module_names != set(loaders)
        ):
            raise ValueError(
                f"Unsupported Triton AOT source format in `{source}`: expected "
                "one matching `CUmodule`, `CUfunction`, and `load_*` symbol per "
                "low-level kernel."
            )

        kernel_names.extend(modules)

    if len(kernel_names) != len(set(kernel_names)):
        raise ValueError(
            "Unsupported Triton AOT source format: duplicate low-level kernel symbols."
        )
    return tuple(kernel_names)


def _triton_context_guard_source(kernel_names: tuple[str, ...]) -> str:
    """Generate the CUDA-context guard linked beside Triton's AOT launchers."""
    declarations = "\n".join(
        (
            f'extern "C" CUmodule {name}_mod;\n'
            f'extern "C" CUfunction {name}_func;\n'
            f'extern "C" void load_{name}(void);'
        )
        for name in kernel_names
    )
    resets_and_loads = "\n".join(
        (
            f"        {name}_mod = nullptr;\n"
            f"        {name}_func = nullptr;\n"
            f"        load_{name}();\n"
            f"        if ({name}_mod == nullptr || {name}_func == nullptr) {{\n"
            "            launch_mutex.unlock();\n"
            "            return CUDA_ERROR_INVALID_HANDLE;\n"
            "        }"
        )
        for name in kernel_names
    )
    stores = "\n".join(
        (
            f"        state.modules[{index}] = {name}_mod;\n"
            f"        state.functions[{index}] = {name}_func;"
        )
        for index, name in enumerate(kernel_names)
    )
    restores = "\n".join(
        (
            f"        {name}_mod = found->second.modules[{index}];\n"
            f"        {name}_func = found->second.functions[{index}];"
        )
        for index, name in enumerate(kernel_names)
    )

    return f"""#include <array>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

{declarations}

namespace {{
struct State {{
    std::array<CUmodule, {len(kernel_names)}> modules{{}};
    std::array<CUfunction, {len(kernel_names)}> functions{{}};
}};

std::mutex launch_mutex;
std::unordered_map<CUcontext, State> context_states;
}}

extern "C" CUresult ninetoothed_triton_enter(void) {{
    launch_mutex.lock();

    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);

    if (result != CUDA_SUCCESS) {{
        launch_mutex.unlock();
        return result;
    }}

    if (context == nullptr) {{
        launch_mutex.unlock();
        return CUDA_ERROR_INVALID_CONTEXT;
    }}

    try {{
        auto found = context_states.find(context);

        if (found == context_states.end()) {{
{resets_and_loads}

            State state{{}};
{stores}
            context_states.emplace(context, state);
        }} else {{
{restores}
        }}
    }} catch (...) {{
        launch_mutex.unlock();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }}

    return CUDA_SUCCESS;
}}

extern "C" void ninetoothed_triton_leave(void) {{
    launch_mutex.unlock();
}}
"""


def _compile_signature(compilation) -> str:
    specs = {spec.name: spec for spec in compilation.kernel.tensors}
    values = []

    for binding in compilation.launch_abi.kernel_args:
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            values.append(f"*{_triton_dtype(specs[binding.source].dtype)}")
        elif binding.kind == "scalar":
            values.append(_triton_scalar_dtype(specs[binding.source].dtype))
        elif binding.kind in {"constexpr", "meta"}:
            if binding.value is None:
                raise ValueError(f"Triton AOT requires a value for `{binding.name}`.")

            values.append(str(binding.value))
        else:
            values.append("i64")

    private_meta = _private_meta_values(compilation)
    values.extend(
        str(private_meta[name])
        for name in dict(compilation.artifact.metadata.get("layout_transfer", {})).get(
            "private_meta_parameters", ()
        )
    )
    values.append(str(_compile_block(compilation)))

    return ",".join(values)


def _triton_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))
    aliases = {
        "float16": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32",
        "float64": "fp64",
        "bool": "i1",
    }

    if name in aliases:
        return aliases[name]

    if name.startswith(("int", "uint")):
        prefix = "i" if name.startswith("int") else "u"

        return prefix + "".join(character for character in name if character.isdigit())

    raise TypeError(f"Unsupported Triton AOT dtype: {dtype!r}.")


def _triton_scalar_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))

    if name in {
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }:
        return "fp64"
    return _triton_dtype(dtype)


def _compile_block(compilation) -> int:
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))
    reduction = dict(
        compilation.artifact.metadata.get("ssa_schedule", {}).get("reduction", {})
    )

    if mode.get("block") or mode.get("scalar"):
        return 1

    if mode.get("vector"):
        total = (
            _constant_reduction_extent(compilation, reduction)
            if reduction.get("mode") == "row-vector"
            else _constant_grid_total(compilation)
        )
        block = 1 << max(0, (total - 1).bit_length())
        limit = compilation.artifact.metadata.get("vector_numel_limit")

        if limit is not None and block > limit:
            raise ValueError(
                f"Triton row-vector reduction extent {total} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )
        return block
    return 256


def _constant_reduction_extent(compilation, reduction) -> int:
    expression = replace_symbols(
        str(reduction["extent"]),
        {
            binding.name: str(binding.value)
            for binding in compilation.launch_abi.kernel_args
            if binding.kind in {"meta", "constexpr"} and binding.value is not None
        },
    )

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT row-vector reductions require a statically "
            "specialized reduction extent."
        ) from exc


def _constant_grid_total(compilation) -> int:
    expression = _specialized_grid_total(compilation)

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT vector programs require a statically specialized domain."
        ) from exc


def _compile_grid(compilation) -> str:
    total = _specialized_grid_total(compilation).replace("//", "/")
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))

    if not any(mode.get(name) for name in ("block", "scalar", "vector")):
        block = _compile_block(compilation)
        total = f"((({total}) + {block - 1}) / {block})"
    return f"{total},1,1"


def _specialized_grid_total(compilation) -> str:
    expression = compilation.launch_plan.grid[0].render()
    replacements = {
        binding.name: str(binding.value)
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"meta", "constexpr"} and binding.value is not None
    }
    replacements.update(
        {
            f"_ninetoothed_{name.lower()}": str(value)
            for name, value in _private_meta_values(compilation).items()
        }
    )

    return replace_symbols(expression, replacements)


def _private_meta_values(compilation) -> dict[str, int]:
    candidates = tuple(compilation.launch_plan.tuning_candidates)

    if not candidates:
        return {}

    return {
        str(name): int(value)
        for name, value in dict(
            candidates[0].get("private_meta_parameters", {})
        ).items()
    }


def _compile_schedule(compilation) -> tuple[int, int]:
    schedule = dict(compilation.artifact.metadata.get("ssa_schedule", {}))
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    selected = dict(candidates[0]) if candidates else {}
    warps = (
        compilation.request.num_warps
        or selected.get("num_warps")
        or schedule.get("num_warps")
        or 4
    )
    stages = (
        compilation.request.num_stages
        or selected.get("num_stages")
        or schedule.get("num_stages")
        or 3
    )

    if isinstance(warps, tuple):
        warps = warps[0]

    if isinstance(stages, tuple):
        stages = stages[0]
    return int(warps), int(stages)


def _aot_wrapper(
    function,
    enter,
    leave,
    abi,
    tensor_specs,
    *,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        KernelLaunchError,
        _bound_values,
        _empty_launch,
        _first_output,
        _public_values,
    )

    specs = {spec.name: spec for spec in tensor_specs}
    runtime_bindings = tuple(
        binding
        for binding in abi.kernel_args
        if binding.kind not in {"constexpr", "meta"}
    )
    function.argtypes = [
        ctypes.c_void_p,
        *(_triton_aot_ctype(binding, specs) for binding in runtime_bindings),
    ]

    def launch(*args, **kwargs):
        import torch

        public = _public_values(abi, args, kwargs, specs=tensor_specs)
        _validate_aot_constants(abi, public)

        if validate_bindings is not None:
            validate_bindings(public)

        if _empty_launch(abi, public):
            return _first_output(abi, public)

        runtime_abi = replace(
            abi,
            kernel_args=runtime_bindings,
        )
        values, keepalive = _bound_values(
            runtime_abi,
            public,
            scalar_mode="cuda",
            specs=specs,
            cuda_scalar=_triton_aot_scalar,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        enter_result = enter()

        if enter_result != 0:
            raise KernelLaunchError(enter_result)

        try:
            result = function(stream, *values)
        finally:
            leave()

        del keepalive

        if result != 0:
            raise KernelLaunchError(result)
        return _first_output(abi, public)

    return launch


def _triton_aot_scalar(value, dtype):
    name = normalize_dtype(str(dtype))

    if hasattr(value, "item"):
        value = value.item()

    if name in {"float16", "bfloat16", "float32", "float64"}:
        return ctypes.c_double(float(value))

    ctype = {
        "bool": ctypes.c_int8,
        "int8": ctypes.c_int8,
        "uint8": ctypes.c_uint8,
        "int16": ctypes.c_int16,
        "uint16": ctypes.c_uint16,
        "int32": ctypes.c_int32,
        "uint32": ctypes.c_uint32,
        "int64": ctypes.c_int64,
        "uint64": ctypes.c_uint64,
    }.get(name)

    if ctype is None:
        raise TypeError(f"Unsupported Triton AOT scalar dtype: {dtype!r}.")
    return ctype(value)


def _triton_aot_ctype(binding, specs):
    if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
        return ctypes.c_void_p

    if binding.kind == "scalar":
        name = normalize_dtype(str(specs[binding.source].dtype))

        if name in {"float16", "bfloat16", "float32", "float64"}:
            return ctypes.c_double

        ctype = {
            "bool": ctypes.c_int8,
            "int8": ctypes.c_int8,
            "uint8": ctypes.c_uint8,
            "int16": ctypes.c_int16,
            "uint16": ctypes.c_uint16,
            "int32": ctypes.c_int32,
            "uint32": ctypes.c_uint32,
            "int64": ctypes.c_int64,
            "uint64": ctypes.c_uint64,
        }.get(name)

        if ctype is None:
            raise TypeError(f"Unsupported Triton AOT scalar dtype: {name!r}.")
        return ctype
    return ctypes.c_int64


def _validate_aot_constants(abi, public) -> None:
    for binding in abi.kernel_args:
        if binding.kind not in {"constexpr", "meta"} or binding.value is None:
            continue

        if binding.source not in public:
            continue

        actual = public[binding.source]

        if hasattr(actual, "item"):
            actual = actual.item()

        if actual != binding.value:
            raise ValueError(
                f"Kernel argument `{binding.source}` is specialized to "
                f"{binding.value!r}, but received {actual!r}."
            )


__all__ = ["TritonMaterializer"]
