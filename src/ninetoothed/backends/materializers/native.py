"""Share native pointer ABIs and verified launch preparation across backends."""

import ctypes
import hashlib
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ninetoothed.dtype import normalize_dtype


def materialize_native_library(
    compilation,
    *,
    source_suffix,
    compile_library,
    wrapper,
    output_dir=None,
):
    """Build and bind a native library using one resolved SDK identity."""
    from ninetoothed.compiler.cache import (
        artifact_directory,
        cache_lock,
        compilation_cache_key,
        compilation_toolchain_identity,
        write_manifest,
        write_source,
    )
    from ninetoothed.compiler.runtime import Handle, _built_manifest, _publish_library

    artifact = compilation.artifact

    toolchain = compilation_toolchain_identity(compilation)
    compiler = toolchain[artifact.backend.value]

    if not compiler.get("available"):
        raise RuntimeError(
            f"The {artifact.backend.value} backend requires its local SDK compiler."
        )

    cache_key = compilation_cache_key(compilation, toolchain=toolchain)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        source_suffix,
        cache_key=cache_key,
    )
    library_name = f"{artifact.kernel_name}.{artifact.backend.value}.so"
    cache_library = artifact_directory(cache_key) / library_name

    with cache_lock(cache_library):
        if not cache_library.is_file():
            compile_library(
                source,
                cache_library,
                arch=compiler.get(
                    "arch",
                    dict(compilation.request.backend_options or {}).get(
                        "arch", "native"
                    ),
                ),
                compiler=compiler["path"],
            )

        write_manifest(
            cache_library.with_suffix(".manifest.json"),
            _built_manifest(
                compilation, cache_key, source, cache_library, toolchain=toolchain
            ),
        )

    library_path = _publish_library(cache_library, output_dir, library_name)
    function = _bind_native_function(cache_library, artifact.entrypoint)
    wrapped = wrapper(
        function,
        compilation.launch_abi,
        compilation.kernel.tensors,
    )

    return Handle(
        compilation,
        function,
        wrapped,
        source,
        library_path,
        cache_key=cache_key,
        toolchain=toolchain,
    )


def _bind_native_function(path, entrypoint, *, snapshot=False):
    if snapshot:
        from ninetoothed.compiler.cache import CACHE_DIR, atomic_write_bytes

        data = Path(path).read_bytes()
        path = (
            CACHE_DIR
            / "loaded-libraries"
            / hashlib.sha256(data).hexdigest()
            / "kernel.so"
        )
        atomic_write_bytes(path, data)

    library = ctypes.CDLL(str(path))
    function = getattr(library, entrypoint)
    function.restype = ctypes.c_int

    return function


def load_native_artifact(built, wrapper):
    """Rebind the saved ABI after target validation, without analyzing SSA."""
    if built.binary_path is None:
        raise ValueError(
            f"Built artifact for {built.source.backend.value} does not contain a binary path."
        )

    from ninetoothed.compiler.runtime import _launch_abi_from_dict, _runtime_specs

    abi, specs = _launch_abi_from_dict(built.abi), _runtime_specs(built.source)

    function = _bind_native_function(
        built.binary_path, built.source.entrypoint, snapshot=True
    )

    return wrapper(function, abi, specs)


@contextmanager
def native_library_output(library):
    """Publish a complete library atomically and clean up failed builds."""
    library.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=library.parent,
        prefix=f".{library.stem}.",
        suffix=library.suffix,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()

    try:
        yield temporary
        os.replace(temporary, library)
    finally:
        temporary.unlink(missing_ok=True)


def _native_argument(binding, value, spec_by_name):
    if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
        return ctypes.c_void_p(value.data_ptr())

    if binding.kind in {"scalar", "constexpr"}:
        spec = spec_by_name.get(binding.source)

        return native_scalar(value, spec.dtype if spec is not None else "int64")
    return ctypes.c_int64(int(value))


_NATIVE_SCALAR_CTYPES = {
    "float32": ctypes.c_float,
    "float64": ctypes.c_double,
    "int8": ctypes.c_int8,
    "uint8": ctypes.c_uint8,
    "int16": ctypes.c_int16,
    "uint16": ctypes.c_uint16,
    "int32": ctypes.c_int32,
    "uint32": ctypes.c_uint32,
    "int64": ctypes.c_int64,
    "uint64": ctypes.c_uint64,
    "bool": ctypes.c_bool,
}

_PACKED_STORAGE_CTYPES = {
    "float16": ctypes.c_uint16,
    "bfloat16": ctypes.c_uint16,
    "float8_e4m3fn": ctypes.c_uint8,
    "float8_e5m2": ctypes.c_uint8,
}


def native_scalar(value, dtype):
    """Convert a scalar to the C representation declared by the backend ABI."""
    dtype = normalize_dtype(str(dtype))

    if dtype in _PACKED_STORAGE_CTYPES:
        import torch

        storage_dtype = (
            torch.uint16 if dtype in {"float16", "bfloat16"} else torch.uint8
        )
        scalar = (
            value.detach().cpu()
            if isinstance(value, torch.Tensor)
            else torch.tensor(value)
        )
        bits = scalar.to(dtype=getattr(torch, dtype)).view(storage_dtype).item()
        ctype = _PACKED_STORAGE_CTYPES[dtype]

        return ctype(bits)

    ctype = _NATIVE_SCALAR_CTYPES.get(dtype)

    if ctype is None:
        raise TypeError(f"Unsupported native scalar dtype: {dtype!r}.")

    return ctype(value.item() if hasattr(value, "item") else value)


def _configure_native_argtypes(function, abi, spec_by_name) -> bool:
    if not isinstance(function, ctypes._CFuncPtr):
        return False

    argtypes = []

    for binding in abi.kernel_args:
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            argtypes.append(ctypes.c_void_p)
        elif binding.kind in {"scalar", "constexpr"}:
            spec = spec_by_name.get(binding.source)
            raw_dt = (
                spec.dtype
                if spec is not None and getattr(spec, "dtype", None) is not None
                else "int64"
            )
            dt = normalize_dtype(str(raw_dt))
            ctype = _NATIVE_SCALAR_CTYPES.get(dt) or _PACKED_STORAGE_CTYPES.get(dt)

            if ctype is None:
                return False

            argtypes.append(ctype)
        else:
            argtypes.append(ctypes.c_int64)

    argtypes.append(ctypes.c_void_p)
    function.argtypes = argtypes

    return True


def _parse_static_dim(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_fast_native_launcher(
    function,
    abi,
    tensor_specs,
    spec_by_name,
    *,
    device_types,
    module,
    stream_attr,
    verified,
    KernelLaunchError,
):
    if (
        not _configure_native_argtypes(function, abi, spec_by_name)
        or abi.named_layout is not None
        or abi.symbol_constraints
        or any("named_layout" in getattr(spec, "attrs", {}) for spec in tensor_specs)
    ):
        return None

    import torch

    runtime = getattr(torch, module, None)

    if runtime is None:
        return None

    current_stream_fn = getattr(runtime, "current_stream", None)
    current_device_fn = getattr(runtime, "current_device", None)

    if current_stream_fn is None:
        return None

    pos_by_name = {name: idx for idx, name in enumerate(abi.public_args)}
    n_public = len(abi.public_args)

    if n_public == 0:
        return None

    need_stride = [False] * n_public
    meta_positions = set()
    extractors = []

    for binding in abi.kernel_args:
        kind = binding.kind

        if kind == "tensor":
            pos = pos_by_name.get(binding.source)

            if pos is None:
                return None

            extractors.append((0, pos, 0))
        elif kind == "shape":
            pos = pos_by_name.get(binding.source)

            if pos is None or binding.dim is None:
                return None

            extractors.append((1, pos, int(binding.dim)))
        elif kind == "stride":
            pos = pos_by_name.get(binding.source)

            if pos is None or binding.dim is None:
                return None

            need_stride[pos] = True
            extractors.append((2, pos, int(binding.dim)))
        elif kind == "meta":
            if binding.source in pos_by_name:
                pos = pos_by_name[binding.source]
                meta_positions.add(pos)
                extractors.append((3, pos, 0))
            elif binding.value is not None:
                extractors.append((4, int(binding.value), 0))
            else:
                return None
        elif kind in {"scalar", "constexpr"}:
            pos = pos_by_name.get(binding.source)

            if pos is None:
                return None

            spec = spec_by_name.get(binding.source)
            raw_dt = (
                spec.dtype
                if spec is not None and getattr(spec, "dtype", None) is not None
                else "int64"
            )
            dt = normalize_dtype(str(raw_dt))

            if dt in _PACKED_STORAGE_CTYPES or dt not in _NATIVE_SCALAR_CTYPES:
                return None

            if dt in {"float32", "float64"}:
                extractors.append((5, pos, 0))
            elif dt == "bool":
                extractors.append((6, pos, 0))
            else:
                extractors.append((3, pos, 0))
        else:
            return None

    memory_sources = {
        b.source
        for b in abi.kernel_args
        if b.kind in {"tensor", "jagged_values", "jagged_offsets"}
    }
    allowed_devices = frozenset(str(d).lower() for d in device_types)
    tensor_type = torch.Tensor
    tensor_checks = []
    scalar_checks = []

    for pos, name in enumerate(abi.public_args):
        spec = spec_by_name.get(name)
        attrs = getattr(spec, "attrs", {}) if spec is not None else {}
        is_mem = name in memory_sources
        src_ndim = int(attrs.get("source_ndim", spec.ndim)) if spec is not None else 0

        if spec is not None and (src_ndim > 0 or is_mem):
            fixed_dims = []

            for axis, raw_dim in enumerate(attrs.get("source_shape", ())):
                parsed_dim = _parse_static_dim(raw_dim)

                if parsed_dim is not None:
                    fixed_dims.append((axis, parsed_dim))

            src_dt = attrs.get("source_dtype", spec.dtype)
            exp_dt = None

            if src_dt is not None:
                exp_dt = getattr(torch, normalize_dtype(str(src_dt)), None)

                if exp_dt is None:
                    return None

            tensor_checks.append(
                (pos, src_ndim, exp_dt, tuple(fixed_dims), need_stride[pos])
            )
        else:
            allowed_scalar_types = (
                (int,) if pos in meta_positions else (int, float, bool)
            )
            scalar_checks.append((pos, allowed_scalar_types))

    if not tensor_checks:
        return None

    tensor_checks = tuple(tensor_checks)
    scalar_checks = tuple(scalar_checks)
    extractors = tuple(extractors)
    empty_names = abi.outputs or tuple(
        b.source
        for b in abi.kernel_args
        if b.kind == "tensor" and b.source is not None
    )
    empty_positions = tuple(
        pos_by_name[name] for name in empty_names if name in pos_by_name
    )
    first_out_pos = pos_by_name[abi.outputs[0]] if abi.outputs else None

    def fast_launch(*args, **kwargs):
        if kwargs or len(args) != n_public:
            return verified(*args, **kwargs)

        shapes = [None] * n_public
        strides = [None] * n_public
        dev = None

        for pos, exp_ndim, exp_dt, fixed_dims, want_stride in tensor_checks:
            arg = args[pos]

            if type(arg) is not tensor_type:
                return verified(*args, **kwargs)

            if exp_dt is not None and arg.dtype is not exp_dt:
                return verified(*args, **kwargs)

            sh = arg.shape

            if len(sh) != exp_ndim:
                return verified(*args, **kwargs)

            if fixed_dims:
                for axis, exp_dim in fixed_dims:
                    if sh[axis] != exp_dim:
                        return verified(*args, **kwargs)

            d = arg.device

            if dev is None:
                if d.type not in allowed_devices:
                    return verified(*args, **kwargs)

                dev = d
            elif d != dev:
                return verified(*args, **kwargs)

            shapes[pos] = sh

            if want_stride:
                strides[pos] = arg.stride()

        if scalar_checks:
            for pos, allowed_types in scalar_checks:
                if type(args[pos]) not in allowed_types:
                    return verified(*args, **kwargs)

        for pos in empty_positions:
            if args[pos].numel() == 0:
                return verified(*args, **kwargs)

        if current_device_fn is not None:
            idx = dev.index

            if idx is not None and current_device_fn() != idx:
                return verified(*args, **kwargs)

        c_args = []

        for code, idx_or_val, dim in extractors:
            if code == 0:
                c_args.append(args[idx_or_val].data_ptr())
            elif code == 1:
                c_args.append(shapes[idx_or_val][dim])
            elif code == 2:
                c_args.append(strides[idx_or_val][dim])
            elif code == 3:
                c_args.append(int(args[idx_or_val]))
            elif code == 4:
                c_args.append(idx_or_val)
            elif code == 5:
                c_args.append(float(args[idx_or_val]))
            else:
                c_args.append(bool(args[idx_or_val]))

        c_args.append(int(getattr(current_stream_fn(dev), stream_attr)))
        result = function(*c_args)

        if result != 0:
            raise KernelLaunchError(result)

        return args[first_out_pos] if first_out_pos is not None else None

    fast_launch._ninetoothed_prepare = verified._ninetoothed_prepare
    fast_launch._ninetoothed_invoke_prepared = verified._ninetoothed_invoke_prepared

    return fast_launch


def native_wrapper(function, abi, tensor_specs, *, device_types, module, stream_attr):
    """Cache numeric FFI arguments behind weak ownership and full value guards."""
    from ninetoothed.compiler.runtime import (
        KernelLaunchError,
        _runtime_wrapper,
        _verified_runtime_launch,
    )

    spec_by_name = {spec.name: spec for spec in tensor_specs}

    def prepare_invocation(values, _static_values, _call_sources):
        bound = []
        device = None

        for binding, value in zip(abi.kernel_args, values):
            if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
                device = (
                    device if device is not None else getattr(value, "device", None)
                )

            bound.append(_native_argument(binding, value, spec_by_name))

        import torch

        runtime = getattr(torch, module, None)

        if runtime is None:
            raise RuntimeError(f"The native backend requires torch.{module}.")

        def launch():
            stream = getattr(runtime.current_stream(device), stream_attr)
            result = function(*bound, ctypes.c_void_p(stream))

            if result != 0:
                raise KernelLaunchError(result)

            return None

        def invoke(_values, _args, _kwargs):
            current_device = getattr(runtime, "current_device", None)
            index = getattr(device, "index", None)

            if (
                current_device is not None
                and index is not None
                and current_device() != index
            ):
                with runtime.device(device):
                    return launch()

            return launch()

        invoke.requires_values = False

        return invoke

    def fallback(*values):
        return prepare_invocation(values, None, None)((), (), {})

    launch = _runtime_wrapper(
        fallback,
        abi,
        specs=tensor_specs,
        device_types=device_types,
        prepare_invocation=prepare_invocation,
    )

    verified = _verified_runtime_launch(launch)
    fast_launch = _build_fast_native_launcher(
        function,
        abi,
        tensor_specs,
        spec_by_name,
        device_types=device_types,
        module=module,
        stream_attr=stream_attr,
        verified=verified,
        KernelLaunchError=KernelLaunchError,
    )

    return fast_launch if fast_launch is not None else verified
