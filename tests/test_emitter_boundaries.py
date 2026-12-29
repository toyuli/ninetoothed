from pathlib import Path

import pytest

_EMITTERS = Path(__file__).parents[1] / "src" / "ninetoothed" / "backends" / "emitters"


def test_shared_ssa_emitter_uses_capabilities_instead_of_backend_flags():
    source = (_EMITTERS / "ssa.py").read_text(encoding="utf-8")

    for marker in (
        "is_cuda",
        "is_triton",
        "is_tilelang",
        "Target.CUDA",
        "Target.TRITON",
        "Target.TILELANG",
    ):
        assert marker not in source


def test_backend_strategies_only_use_public_shared_emitter_hooks():
    for name in ("cuda.py", "triton.py", "tilelang.py"):
        source = (_EMITTERS / name).read_text(encoding="utf-8")
        assert "common._" not in source


def test_serial_two_pass_reduction_hoists_loop_invariant_inner_reduction():
    pytest.importorskip("triton")
    import ninetoothed
    import ninetoothed.language as ntl
    from ninetoothed import Tensor
    from ninetoothed.compiler import lower as lower_application

    def _dynamic_row_arrangement(x, y):
        return x.tile((1, -1)), y.tile((1, -1))

    def _two_pass_log_softmax_application(x, y):
        x_f32 = ntl.cast(x, ntl.float32)
        row_max = ntl.max(x_f32, 1)
        shifted = x_f32 - row_max[:, None]
        denom = ntl.sum(ntl.exp(shifted), 1)
        y = ntl.cast(shifted - ntl.log(denom[:, None]), y.dtype)  # noqa: F841

    tensors = (
        Tensor(2, dtype=ninetoothed.float32),
        Tensor(2, dtype=ninetoothed.float32),
    )
    triton_src = lower_application(
        _dynamic_row_arrangement,
        _two_pass_log_softmax_application,
        tensors,
        backend="triton",
    ).primary_source
    triton_for_lines = [
        line for line in triton_src.splitlines() if line.lstrip().startswith("for ")
    ]
    assert len(triton_for_lines) == 2, triton_for_lines
    first_indent = len(triton_for_lines[0]) - len(triton_for_lines[0].lstrip())
    second_indent = len(triton_for_lines[1]) - len(triton_for_lines[1].lstrip())
    assert first_indent == second_indent

    cuda_src = lower_application(
        _dynamic_row_arrangement,
        _two_pass_log_softmax_application,
        tensors,
        backend="cuda",
    ).primary_source
    cuda_reduce_loops = [
        line
        for line in cuda_src.splitlines()
        if line.lstrip().startswith("for (") and "_elem" in line
    ]
    assert len(cuda_reduce_loops) == 2, cuda_reduce_loops


def test_tile_and_symbol_simplification_eliminates_redundant_row_divisors():
    pytest.importorskip("triton")
    import ninetoothed
    from ninetoothed import Symbol, Tensor, block_size
    from ninetoothed.compiler import lower as lower_application

    assert repr(Symbol(0) < Symbol(1)) == "True"
    assert repr(Symbol(0) >= Symbol(0)) == "True"
    assert repr((Symbol(0) < Symbol(1)) & Symbol("cond")) == "cond"
    assert repr(Symbol("idx") % Symbol(1)) == "0"

    row_x = Tensor(2, dtype=ninetoothed.float32).tile((1, -1))
    assert row_x.shape[1] == 1

    def _elem_arr(x, y, BS=block_size()):
        return x.tile((BS,)), y.tile((BS,))

    def _elem_app(x, y):
        y = x + 1.0  # noqa: F841

    src = lower_application(
        _elem_arr,
        _elem_app,
        (Tensor(1, dtype=ninetoothed.float32), Tensor(1, dtype=ninetoothed.float32)),
        backend="triton",
    ).primary_source
    assert "block = max(256, triton.next_power_of_2(" in src
    assert "- 1 + 1 - 1 + 1" not in src


def test_kronecker_delta_sum_collapses_linear_offset_scan():
    pytest.importorskip("triton")
    import ninetoothed.language as ntl
    from ninetoothed import Tensor
    from ninetoothed.compiler import lower as lower_application

    def _gather_arr(index, weight, out):
        idx_arr = index[:, None, None].expand((-1, 13, 29))
        w_arr = weight.permute((1, 0))[None, :, :].expand((index.shape[0], -1, -1))
        out_arr = out.unsqueeze(2).tile((1, 13, 1))
        out_arr.dtype = out_arr.dtype.squeeze(2)
        return idx_arr.tile((1, 13, 29)), w_arr.tile((1, 13, 29)), out_arr

    def _gather_app(index, weight, out):
        out = ntl.sum(weight * (index == weight.offsets(0)), axis=2)  # noqa: F841

    src = lower_application(
        _gather_arr,
        _gather_app,
        (Tensor(1), Tensor(2), Tensor(2)),
        backend="triton",
    ).primary_source
    assert "for " not in src
    assert "_ksafe_" in src and "tl.where(" in src



