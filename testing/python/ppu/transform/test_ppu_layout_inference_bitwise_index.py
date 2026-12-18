"""Regression tests for normalizing affine-equivalent bitwise buffer indices
before layout inference (PPU and common LayoutInference passes).
"""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.ppu.transform
import tilelang.testing
from tvm import IRModule, tirx
from tvm.target import Target
from tvm.tirx.stmt_functor import post_order_visit


def _run_prologue_to_layout(func, target: Target, use_ppu_pass: bool) -> IRModule:
    mod = IRModule({"main": func})
    with target:
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
        mod = tilelang.transform.LegalizeNegativeIndex()(mod)
        mod = tilelang.transform.InjectAssumes()(mod)
        mod = tilelang.transform.Simplify()(mod)
        mod = tilelang.transform.LayoutReducer()(mod)
        mod = tilelang.transform.IfStmtBinding()(mod)
        mod = tilelang.transform.PipelinePlanning()(mod)
        mod = tilelang.transform.InjectSoftwarePipeline()(mod)
        mod = tilelang.transform.Simplify()(mod)
        if use_ppu_pass:
            mod = tilelang.ppu.transform.AnnotateChainedGemm()(mod)
            mod = tilelang.ppu.transform.LayoutInference()(mod)
        else:
            mod = tilelang.transform.LayoutInference()(mod)
    return mod


def _collect_layout_map(func: tirx.PrimFunc) -> dict[str, object]:
    layouts: dict[str, object] = {}

    def visit(node):
        if isinstance(node, tirx.SBlock) and "layout_map" in node.annotations:
            for buf, layout in node.annotations["layout_map"].items():
                layouts[buf.name] = layout

    post_order_visit(func.body, visit)
    return layouts


def _collect_index_call_ops(func: tirx.PrimFunc) -> set[str]:
    ops: set[str] = set()

    def collect_expr(expr):
        def visit_expr(node):
            if isinstance(node, tirx.Call) and hasattr(node.op, "name"):
                ops.add(node.op.name)

        post_order_visit(expr, visit_expr)

    def visit(node):
        if isinstance(node, (tirx.BufferLoad, tirx.BufferStore)):
            for idx in node.indices:
                collect_expr(idx)

    post_order_visit(func.body, visit)
    return ops


def _collect_value_call_ops(func: tirx.PrimFunc) -> set[str]:
    ops: set[str] = set()

    def visit(node):
        if isinstance(node, tirx.BufferStore):

            def visit_val(expr):
                if isinstance(expr, tirx.Call) and hasattr(expr.op, "name"):
                    ops.add(expr.op.name)

            post_order_visit(node.value, visit_val)

    post_order_visit(func.body, visit)
    return ops


def _make_mhc_stage0_prim_func(
    index_mode: str,
    hc_mult3: int = 12,
    hc_hidden_size: int = 4096,
    split_k: int = 4,
    token_block: int = 32,
    hidden_block: int = 256,
    threads: int = 128,
    num_stages: int = 2,
):
    split_size = hc_hidden_size // split_k
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def mhc_pre_gemm_sqrsum_splitk_stage_0(
        x: T.Tensor[(num_tokens, hc_hidden_size), T.bfloat16],
        fn: T.Tensor[(hc_mult3, hc_hidden_size), T.float32],
        out_partial: T.Tensor[(split_k, num_tokens, 32), T.float32],
        sqrsum_partial: T.Tensor[(split_k, num_tokens), T.float32],
    ):
        with T.Kernel(T.ceildiv(num_tokens, token_block), split_k, threads=threads) as (px, bz):
            out_frag = T.alloc_fragment((token_block, 32), T.float32)
            sq_part4 = T.alloc_fragment((token_block, 4), T.float32)
            T.fill(out_frag, 0.0)
            T.fill(sq_part4, 0.0)

            k_base = bz * split_size

            for pz in T.Pipelined(split_size // hidden_block, num_stages=num_stages):
                x_smem = T.alloc_shared((token_block, hidden_block), T.bfloat16)
                fn_smem = T.alloc_shared((32, hidden_block), T.float32)

                T.annotate_layout({x_smem: tilelang.layout.make_swizzled_layout(x_smem)})

                T.copy(x[px * token_block, k_base + pz * hidden_block], x_smem)
                T.copy(fn[0, k_base + pz * hidden_block], fn_smem)

                x_f16 = T.alloc_fragment((token_block, hidden_block), T.bfloat16)
                T.copy(x_smem, x_f16)
                x_f = T.alloc_fragment((token_block, hidden_block), T.float32)
                T.copy(x_f16, x_f)

                for jj in T.serial(hidden_block // 4):
                    for i, j in T.Parallel(token_block, 4):
                        if index_mode == "shift_add":
                            v = x_f[i, (jj << 2) + j]
                        elif index_mode == "shift_or":
                            v = x_f[i, (jj << 2) | j]
                        elif index_mode == "mul_add":
                            v = x_f[i, jj * 4 + j]
                        else:
                            raise ValueError(f"Unknown index_mode: {index_mode}")
                        sq_part4[i, j] += v * v

                T.gemm(
                    x_f,
                    fn_smem,
                    out_frag,
                    transpose_A=False,
                    transpose_B=True,
                    clear_accum=False,
                )

            sq_l = T.alloc_fragment((token_block,), T.float32)
            T.reduce_sum(sq_part4, sq_l)

            rem_tokens = num_tokens - px * token_block

            for i in T.Parallel(token_block):
                if i < rem_tokens:
                    sqrsum_partial[bz, px * token_block + i] = sq_l[i]

            for i, j in T.Parallel(token_block, 32):
                if i < rem_tokens:
                    out_partial[bz, px * token_block + i, j] = out_frag[i, j]

    return mhc_pre_gemm_sqrsum_splitk_stage_0


@pytest.mark.parametrize("use_ppu_pass", [True, False])
@pytest.mark.parametrize("index_mode", ["shift_add", "shift_or"])
def test_layout_inference_pipelined_shift_gemm_fragment(use_ppu_pass, index_mode):
    """Pipelined fragment indexing with shift_left/disjoint bitwise_or must infer
    the exact same closed layout as mul_add on both PPU and common LayoutInference.
    """
    target = Target({"kind": "ppu", "arch": "ppu_15"})
    ref_mod = _run_prologue_to_layout(_make_mhc_stage0_prim_func("mul_add"), target, use_ppu_pass=use_ppu_pass)
    bit_mod = _run_prologue_to_layout(_make_mhc_stage0_prim_func(index_mode), target, use_ppu_pass=use_ppu_pass)

    ref_layouts = _collect_layout_map(ref_mod["main"])
    bit_layouts = _collect_layout_map(bit_mod["main"])

    assert "sq_part4" in bit_layouts
    assert "x_f" in bit_layouts
    assert bit_layouts["sq_part4"].is_equal(ref_layouts["sq_part4"])
    assert bit_layouts["x_f"].is_equal(ref_layouts["x_f"])

    index_ops = _collect_index_call_ops(bit_mod["main"])
    assert "tirx.shift_left" not in index_ops
    assert "tirx.bitwise_or" not in index_ops


def test_layout_inference_direct_indirect_bind_and_free_mode():
    """Direct LayoutInference without tl.Simplify handles Bind-bound shifted indices
    and free-mode CompleteBufferFragment on shift_left/shift_right/bitwise_and.
    """
    target = Target({"kind": "ppu", "arch": "ppu_15"})

    @T.prim_func
    def direct_shift_kernel(A: T.Tensor((32,), T.float32), B: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((32,), T.float32)
            for i, j in T.Parallel(8, 4):
                col = (i << 2) + j
                frag[col] = A[col]
            for k in T.Parallel(32):
                B[k] = frag[((k >> 2) << 2) | (k & 3)]

    mod = IRModule({"main": direct_shift_kernel})
    with target:
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.ppu.transform.LayoutInference()(mod)

    layouts = _collect_layout_map(mod["main"])
    assert "frag" in layouts
    index_ops = _collect_index_call_ops(mod["main"])
    assert "tirx.shift_left" not in index_ops
    assert "tirx.shift_right" not in index_ops
    assert "tirx.bitwise_and" not in index_ops
    assert "tirx.bitwise_or" not in index_ops


def test_bitwise_normalizer_preserves_data_ops_and_non_affine_indices():
    """Data-path bitwise ops, overlapping bitwise_or, bitwise_xor, and potentially
    negative signed shifts must remain untouched.
    """
    target = Target({"kind": "ppu", "arch": "ppu_15"})

    @T.prim_func
    def preserve_kernel(
        inp: T.Tensor((32,), T.int32),
        out_val: T.Tensor((32,), T.int32),
        out_overlap: T.Tensor((8, 4), T.int32),
        out_xor: T.Tensor((32,), T.int32),
        out_neg: T.Tensor((16,), T.int32),
    ):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(32):
                # Data-path shift/or must stay bitwise.
                out_val[i] = T.bitwise_or(T.shift_left(inp[i], 2), 1)
                # Swizzle bitwise_xor in buffer index must stay intact.
                out_xor[i] = inp[T.bitwise_xor(i, 1)]
            for i, j in T.Parallel(8, 4):
                # (i << 1) has bit 1 set for odd i, overlapping j in [0, 4).
                out_overlap[i, j] = inp[(i << 1) | j]
            for i in T.Parallel(16):
                signed_idx = i - 4
                # signed_idx can be negative [-4, 11], so shift_left must not be rewritten.
                out_neg[i] = inp[T.max(T.shift_left(signed_idx, 1), 0)]

    mod = IRModule({"main": preserve_kernel})
    with target:
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.ppu.transform.LayoutInference()(mod)

    val_ops = _collect_value_call_ops(mod["main"])
    assert "tirx.shift_left" in val_ops
    assert "tirx.bitwise_or" in val_ops

    idx_ops = _collect_index_call_ops(mod["main"])
    assert "tirx.bitwise_xor" in idx_ops
    assert "tirx.bitwise_or" in idx_ops
    assert "tirx.shift_left" in idx_ops


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("index_mode", ["shift_add", "shift_or"])
@pytest.mark.parametrize("hidden_block,threads", [(256, 128), (128, 256)])
def test_ppu_mhc_pre_gemm_sqrsum_bitwise_index_e2e(index_mode, hidden_block, threads):
    """End-to-end real-card verification of the mhc_pre_gemm_sqrsum_splitk_stage_0
    pattern with shifted/ORed fragment indices vs PyTorch reference and mul_add.
    """
    torch.manual_seed(42)
    t_tok, m3, hidden, split_k = 256, 12, 4096, 4
    split_size = hidden // split_k

    x = (torch.rand((t_tok, hidden)) * 1.4 - 0.7).to(torch.bfloat16).cuda()
    fn_w = (torch.rand((m3, hidden)) * 1.4 - 0.7).to(torch.float32).cuda()

    ref_kernel = tilelang.compile(
        _make_mhc_stage0_prim_func("mul_add", m3, hidden, split_k, 32, hidden_block, threads),
        target="ppu",
    )
    bit_kernel = tilelang.compile(
        _make_mhc_stage0_prim_func(index_mode, m3, hidden, split_k, 32, hidden_block, threads),
        target="ppu",
    )

    # Generated device code must match the mul_add kernel (no spilled fragment indexing).
    assert bit_kernel.get_kernel_source() == ref_kernel.get_kernel_source()

    op_ref = torch.zeros((split_k, t_tok, 32), dtype=torch.float32, device="cuda")
    sp_ref = torch.zeros((split_k, t_tok), dtype=torch.float32, device="cuda")
    ref_kernel(x, fn_w, op_ref, sp_ref)

    op_bit = torch.zeros((split_k, t_tok, 32), dtype=torch.float32, device="cuda")
    sp_bit = torch.zeros((split_k, t_tok), dtype=torch.float32, device="cuda")
    bit_kernel(x, fn_w, op_bit, sp_bit)
    torch.cuda.synchronize()

    torch.testing.assert_close(op_bit, op_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(sp_bit, sp_ref, atol=0.0, rtol=0.0)

    x_f32 = x.cpu().float()
    fn_f32 = fn_w.cpu().float()
    torch_op = torch.stack(
        [x_f32[:, i * split_size : (i + 1) * split_size] @ fn_f32[:, i * split_size : (i + 1) * split_size].T for i in range(split_k)]
    )
    torch_sp = torch.stack([(x_f32[:, i * split_size : (i + 1) * split_size] ** 2).sum(dim=-1) for i in range(split_k)])

    torch.testing.assert_close(op_bit[:, :, :m3].cpu(), torch_op, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(sp_bit.cpu(), torch_sp, atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_ppu
def test_ppu_free_mode_bitwise_fragment_and_overlapping_or_e2e():
    """End-to-end real-card check for free-mode shift/mask fragment indices and
    non-disjoint bitwise_or index preservation.
    """

    @T.prim_func
    def free_mode_kernel(
        src: T.Tensor((32, 16), T.float32),
        dst: T.Tensor((32, 16), T.float32),
    ):
        with T.Kernel(1, threads=128):
            frag = T.alloc_fragment((32, 16), T.float32)
            for i, jh, jl in T.Parallel(32, 4, 4):
                frag[i, (jh << 2) + jl] = src[i, (jh << 2) | jl]
            for i, j in T.Parallel(32, 16):
                dst[i, j] = frag[i, ((j >> 2) << 2) | (j & 3)] * 2.0

    @T.prim_func
    def shift_right_mask_kernel(
        src: T.Tensor((16, 4), T.float32),
        dst: T.Tensor((64,), T.float32),
    ):
        with T.Kernel(1, threads=64):
            frag = T.alloc_fragment((16, 4), T.float32)
            for i, j in T.Parallel(16, 4):
                frag[i, j] = src[i, j]
            for k in T.Parallel(64):
                dst[k] = frag[k >> 2, k & 3] + 1.0

    @T.prim_func
    def overlap_or_kernel(
        src: T.Tensor((32,), T.int32),
        dst: T.Tensor((8, 4), T.int32),
    ):
        with T.Kernel(1, threads=32):
            for i, j in T.Parallel(8, 4):
                dst[i, j] = src[(i << 1) | j]

    k1 = tilelang.compile(free_mode_kernel, target="ppu")
    src1 = torch.randn((32, 16), dtype=torch.float32, device="cuda")
    dst1 = torch.empty_like(src1)
    k1(src1, dst1)
    torch.cuda.synchronize()
    torch.testing.assert_close(dst1, src1 * 2.0, atol=0.0, rtol=0.0)

    k_srm = tilelang.compile(shift_right_mask_kernel, target="ppu")
    src_srm = torch.randn((16, 4), dtype=torch.float32, device="cuda")
    dst_srm = torch.empty((64,), dtype=torch.float32, device="cuda")
    k_srm(src_srm, dst_srm)
    torch.cuda.synchronize()
    torch.testing.assert_close(dst_srm, src_srm.reshape(-1) + 1.0, atol=0.0, rtol=0.0)

    k2 = tilelang.compile(overlap_or_kernel, target="ppu")
    src2 = torch.arange(32, dtype=torch.int32, device="cuda")
    dst2 = torch.empty((8, 4), dtype=torch.int32, device="cuda")
    k2(src2, dst2)
    torch.cuda.synchronize()
    expected = torch.tensor([[(i << 1) | j for j in range(4)] for i in range(8)], dtype=torch.int32, device="cuda")
    torch.testing.assert_close(dst2, expected, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    tilelang.testing.main()
