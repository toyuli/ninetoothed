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


def test_broadcast_safe_nd_index_mask_simplification_and_periodic_kronecker():
    import ninetoothed.language as ntl
    from ninetoothed import Tensor
    from ninetoothed.backends.emitters.expressions import (
        simplify_python_index_expr,
        simplify_python_mask_expr,
    )
    from ninetoothed.compiler import lower as lower_application

    # Associative constant folding
    assert simplify_python_index_expr("(weight_size_0 + 1 - 1) * s0") == "weight_size_0 * s0"

    # 2D quotient-remainder simplification preserving (BM, BN) shape
    expr_2d = (
        "(((tl.arange(0, ninetoothed_meta_prefix_BM)[:, None] * ninetoothed_meta_prefix_BN "
        "+ tl.arange(0, ninetoothed_meta_prefix_BN)[None, :]) // ninetoothed_meta_prefix_BN) * s0 "
        "+ ((tl.arange(0, ninetoothed_meta_prefix_BM)[:, None] * ninetoothed_meta_prefix_BN "
        "+ tl.arange(0, ninetoothed_meta_prefix_BN)[None, :]) % ninetoothed_meta_prefix_BN) * s1)"
    )
    assert simplify_python_index_expr(expr_2d) == (
        "tl.arange(0, ninetoothed_meta_prefix_BM)[:, None] * s0 "
        "+ tl.arange(0, ninetoothed_meta_prefix_BN)[None, :] * s1"
    )

    # Broadcast-only 2D expression must preserve rank/axes (never collapse to (BM, 1))
    bcast_only = (
        "((tl.arange(0, ninetoothed_meta_prefix_BM)[:, None] * ninetoothed_meta_prefix_BN "
        "+ tl.arange(0, ninetoothed_meta_prefix_BN)[None, :]) // ninetoothed_meta_prefix_BN) * s0"
    )
    assert simplify_python_index_expr(bcast_only) == bcast_only

    # Flattened N-D mask tautologies collapse to primary upper bound
    flat_mask = (
        "(offsets < x_size_0 * x_size_1 * x_size_2) "
        "& (offsets // (x_size_1 * x_size_2) < x_size_0) "
        "& (offsets // (x_size_1 * x_size_2) >= 0) "
        "& (offsets % (x_size_1 * x_size_2) // x_size_2 < x_size_1) "
        "& (offsets % (x_size_1 * x_size_2) % x_size_2 < x_size_2)"
    )
    assert simplify_python_mask_expr(flat_mask) == "offsets < x_size_0 * x_size_1 * x_size_2"

    # Periodic multi-segment Kronecker-delta gather eliminates full scan loop
    v_tok = Tensor(0, constexpr=True, value=23, name="vocab")
    d_tok = Tensor(0, constexpr=True, value=7, name="dim")
    b_tok = Tensor(0, constexpr=True, value=3, name="bag")

    def _p_arr(index, weight, out, vocab, dim, bag):
        idx_a = (
            index[:, None, :, None]
            .expand((-1, dim.value, -1, vocab.value))
            .flatten(start_dim=2)
            .flatten(end_dim=2)
        )
        w_a = (
            weight.permute((1, 0))[None, :, None, :]
            .expand((index.shape[0], -1, bag.value, -1))
            .flatten(start_dim=2)
            .flatten(end_dim=2)
        )
        return (
            idx_a.tile((1, bag.value * vocab.value)),
            w_a.tile((1, bag.value * vocab.value)),
            out.flatten().tile((1,)),
            vocab,
            dim,
            bag,
        )

    def _p_app(index, weight, out, vocab, dim, bag):
        out = ntl.sum(weight * (index == weight.offsets(0)), axis=1)  # noqa: F841

    # Dynamic-weight periodic Kronecker-delta emits guarded O(B) gather + exact fallback
    p_src = lower_application(
        _p_arr,
        _p_app,
        (Tensor(2), Tensor(2), Tensor(2), v_tok, d_tok, b_tok),
        backend="triton",
        max_num_configs=1,
    ).primary_source
    assert "+ 1 - 1" not in p_src
    assert "_vsafe2_" in p_src and "== 23)" in p_src

    # Static-weight & static-bag periodic Kronecker-delta emits unconditional loop-free O(B) gather
    p_static_src = lower_application(
        _p_arr,
        _p_app,
        (Tensor(shape=(4, 3)), Tensor(shape=(23, 7)), Tensor(shape=(4, 7)), v_tok, d_tok, b_tok),
        backend="triton",
        max_num_configs=1,
    ).primary_source
    assert "for " not in p_static_src
    assert "_vsafe2_" in p_static_src
