"""Hardware execution tests for PPU cache policies, AIU cache ops, and tilelang.ppu __ld*/__st* builtins."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.ppu as tl_ppu
import tilelang.testing
from tilelang.layout import make_full_bank_swizzled_layout


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("load_policy", ["ca", "cr", "cg", "rt", "cs", "cv", "bl", "ba"])
@pytest.mark.parametrize("store_policy", ["wb", "cg", "wt", "cs", "bl", "ba"])
def test_ppu_copy_simt_cache_policies_runtime(load_policy, store_policy):
    @tilelang.jit(target="ppu", out_idx=[1])
    def copy_kernel():
        @T.prim_func
        def main(A: T.Tensor((1024,), "bfloat16"), B: T.Tensor((1024,), "bfloat16")):
            with T.Kernel(4, threads=32) as bx:
                frag = T.alloc_fragment((256,), "bfloat16")
                T.copy(
                    A[bx * 256 : (bx + 1) * 256],
                    frag,
                    annotations=tl_ppu.copy_annotations(load_cache_policy=load_policy),
                )
                T.copy(
                    frag,
                    B[bx * 256 : (bx + 1) * 256],
                    annotations=tl_ppu.copy_annotations(store_cache_policy=store_policy),
                )

        return main

    k = copy_kernel()
    x = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
    y = k(x)
    torch.testing.assert_close(y, x, atol=0, rtol=0)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "dtype_str,torch_dtype,n",
    [
        ("uint8", torch.uint8, 300),
        ("float16", torch.float16, 301),
        ("bfloat16", torch.bfloat16, 515),
        ("float32", torch.float32, 259),
    ],
)
def test_ppu_copy_cache_policy_dtypes_and_tails(dtype_str, torch_dtype, n):
    block = 128

    @tilelang.jit(target="ppu", out_idx=[1])
    def tail_copy():
        @T.prim_func
        def main(A: T.Tensor((n,), dtype_str), B: T.Tensor((n,), dtype_str)):
            with T.Kernel(T.ceildiv(n, block), threads=32) as bx:
                frag = T.alloc_fragment((block,), dtype_str)
                T.copy(
                    A[bx * block : bx * block + block],
                    frag,
                    annotations=tl_ppu.copy_annotations(load_cache_policy="cv"),
                )
                T.copy(
                    frag,
                    B[bx * block : bx * block + block],
                    annotations=tl_ppu.copy_annotations(store_cache_policy="wt"),
                )

        return main

    k = tail_copy()
    if torch_dtype == torch.uint8:
        x = torch.randint(0, 255, (n,), dtype=torch_dtype, device="cuda")
    else:
        x = torch.randn(n, dtype=torch_dtype, device="cuda")
    y = k(x)
    torch.testing.assert_close(y, x, atol=0, rtol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("policy", ["cg", "rt", "cs", "bl", "ba"])
@pytest.mark.parametrize("prefetch", [0, 64, 128, 256])
def test_ppu_copy_aiu_cache_policy_runtime(policy, prefetch):
    @tilelang.jit(target="ppu", out_idx=[1], pass_configs={"tl.disable_aiu_lower": False})
    def aiu_copy():
        @T.prim_func
        def main(A: T.Tensor((32, 64), "float16"), B: T.Tensor((32, 64), "float16")):
            with T.Kernel(1, threads=64):
                s = T.alloc_shared((32, 64), "float16")
                T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
                T.copy(
                    A,
                    s,
                    prefer_instruction="aiu",
                    annotations=tl_ppu.copy_annotations(load_cache_policy=policy, aiu_prefetch=prefetch),
                )
                T.copy(s, B, annotations=tl_ppu.copy_annotations(store_cache_policy="wt"))

        return main

    k = aiu_copy()
    x = torch.randn((32, 64), dtype=torch.float16, device="cuda")
    y = k(x)
    torch.testing.assert_close(y, x, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_explicit_ldcv_stwt_intrinsics_runtime():
    @tilelang.jit(target="ppu", out_idx=[1])
    def kernel():
        @T.prim_func
        def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32")):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.__stwt(Y[tx], tl_ppu.__ldcv(X[tx]) + 1.0)
                tl_ppu.__stcg(Y[tx + 32], tl_ppu.__ldcg(X[tx + 32]) + 2.0)
                tl_ppu.__stcs(Y[tx + 64], tl_ppu.__ldcs(X[tx + 64]) + 3.0)
                tl_ppu.__stwb(Y[tx + 96], tl_ppu.__ldca(X[tx + 96]) + 4.0)
                loc = T.alloc_local((4,), "float32")
                loc[0:4] = tl_ppu.__ldcv(X[128 + tx * 4 : 128 + tx * 4 + 4])
                tl_ppu.__stwt(Y[128 + tx * 4 : 128 + tx * 4 + 4], loc[0:4])

        return main

    k = kernel()
    x = torch.randn(256, dtype=torch.float32, device="cuda")
    y = k(x)
    ref = x.clone()
    ref[:32] += 1.0
    ref[32:64] += 2.0
    ref[64:96] += 3.0
    ref[96:128] += 4.0
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_name", ["__ldg", "__ldcv", "__ldcg", "__ldcs", "__ldca"])
def test_ppu_cached_load_parallel_vectorize_runtime(op_name):
    ld_fn = getattr(tl_ppu, op_name)

    @tilelang.jit(target="ppu", out_idx=[1])
    def kernel():
        @T.prim_func
        def main(X: T.Tensor((1024,), "bfloat16"), Y: T.Tensor((1024,), "bfloat16")):
            with T.Kernel(4, threads=32) as bx:
                for i in T.Parallel(256):
                    Y[bx * 256 + i] = ld_fn(X[bx * 256 + i])

        return main

    k = kernel()
    x = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
    y = k(x)
    torch.testing.assert_close(y, x, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_cached_load_broadcast_gather_and_oob_tail_runtime():
    @tilelang.jit(target="ppu", out_idx=[2])
    def broadcast_kernel():
        @T.prim_func
        def main(
            X: T.Tensor((512,), "float32"),
            scale: T.Tensor((1,), "float32"),
            Y: T.Tensor((512,), "float32"),
        ):
            with T.Kernel(2, threads=32) as bx:
                for i in T.Parallel(256):
                    Y[bx * 256 + i] = tl_ppu.__ldcv(X[bx * 256 + i]) * tl_ppu.__ldcg(scale[0])

        return main

    k_bcast = broadcast_kernel()
    x = torch.randn(512, dtype=torch.float32, device="cuda")
    s = torch.tensor([2.5], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(k_bcast(x, s), x * s, atol=1e-5, rtol=1e-5)

    @tilelang.jit(target="ppu", out_idx=[1])
    def tail_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "bfloat16"), Y: T.Tensor((301,), "bfloat16")):
            with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
                frag = T.alloc_fragment((128,), "bfloat16")
                for i in T.Parallel(128):
                    frag[i] = tl_ppu.__ldcv(X[bx * 128 + i])
                T.copy(frag, Y[bx * 128 : bx * 128 + 128])

        return main

    k_tail = tail_kernel()
    x_tail = torch.randn(301, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(k_tail(x_tail), x_tail, atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[2])
    def gather_kernel():
        @T.prim_func
        def main(
            X: T.Tensor((512,), "float32"),
            idx: T.Tensor((128,), "int32"),
            Y: T.Tensor((128,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                for i in T.Parallel(128):
                    Y[i] = tl_ppu.__ldcv(X[i * 2]) + tl_ppu.__ldcs(X[idx[i]])

        return main

    k_gather = gather_kernel()
    idx = torch.randint(0, 512, (128,), dtype=torch.int32, device="cuda")
    ref_gather = x[0:256:2] + x[idx.long()]
    torch.testing.assert_close(k_gather(x, idx), ref_gather, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_ppu_scalar_cached_load_store_per_thread_runtime():
    @tilelang.jit(target="ppu", out_idx=[1])
    def kernel():
        @T.prim_func
        def main(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.__stwt(B[tx], tl_ppu.__ldcv(A[tx]))

        return main

    k = kernel()
    x = torch.arange(32, dtype=torch.float32, device="cuda") + 1.0
    y = k(x)
    torch.testing.assert_close(y, x, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_cached_load_store_nonzero_elem_offset_view_runtime():
    @tilelang.jit(target="ppu")
    def offset_view_kernel():
        @T.prim_func
        def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            X_view = T.decl_buffer((64,), "float32", data=X.data, elem_offset=32)
            Y_view = T.decl_buffer((64,), "float32", data=Y.data, elem_offset=32)
            with T.Kernel(1, threads=16):
                tx = T.get_thread_binding(0)
                v = tl_ppu.__ldcv(X_view[tx * 4 : tx * 4 + 4])
                tl_ppu.__stwt(Y_view[tx * 4 : tx * 4 + 4], v)

        return main

    x = torch.arange(128, dtype=torch.float32, device="cuda") + 10.0
    y = torch.full((128,), -7.0, dtype=torch.float32, device="cuda")
    offset_view_kernel()(x, y)
    expected = torch.full((128,), -7.0, dtype=torch.float32, device="cuda")
    expected[32:96] = x[32:96]
    torch.testing.assert_close(y, expected, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_cached_load_store_tails_cast_and_lower_ldgstg_runtime():
    @tilelang.jit(target="ppu", out_idx=[1])
    def vec_tail_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
            with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
                tx = T.get_thread_binding(0)
                base = bx * 128 + tx * 4
                v = tl_ppu.__ldcv(X[base : base + 4])
                tl_ppu.__stwt(Y[base : base + 4], v)

        return main

    x = torch.randn(301, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(vec_tail_kernel()(x), x, atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[1])
    def raw_region_val_tail_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
            with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
                tx = T.get_thread_binding(0)
                base = bx * 128 + tx * 4
                tl_ppu.__stwt(Y[base : base + 4], X[base : base + 4])

        return main

    x_nonzero = torch.arange(301, dtype=torch.float32, device="cuda") + 1.5
    torch.testing.assert_close(raw_region_val_tail_kernel()(x_nonzero), x_nonzero, atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[1])
    def packed_vec_tail_kernel():
        @T.prim_func
        def main(X: T.Tensor((152,), "int32"), Y: T.Tensor((301,), "bfloat16")):
            with T.Kernel(T.ceildiv(301, 256), threads=32) as bx:
                tx = T.get_thread_binding(0)
                x_base = bx * 128 + tx * 4
                y_base = bx * 256 + tx * 8
                packed = tl_ppu.__ldcv(X[x_base : x_base + 4])
                tl_ppu.__stwt(Y[y_base : y_base + 8], packed)

        return main

    bf16_padded = torch.randn(304, dtype=torch.bfloat16, device="cuda")
    packed_in = bf16_padded.view(torch.int32)
    packed_out = packed_vec_tail_kernel()(packed_in)
    torch.testing.assert_close(packed_out, bf16_padded[:301], atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[1])
    def scalar_tail_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
            with T.Kernel(T.ceildiv(301, 32), threads=32) as bx:
                tx = T.get_thread_binding(0)
                idx = bx * 32 + tx
                tl_ppu.__stwt(Y[idx], tl_ppu.__ldcv(X[idx]))

        return main

    torch.testing.assert_close(scalar_tail_kernel()(x), x, atol=0, rtol=0)

    @tilelang.jit(target="ppu")
    def region_cast_kernel():
        @T.prim_func
        def main(X: T.Tensor((4,), "float32"), Y: T.Tensor((8,), "float16"), Z: T.Tensor((8,), "float16")):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                if tx == 0:
                    tl_ppu.__stwt(Y[0:1], 1.5)
                    tl_ppu.__stwt(Y[1:2], X[0])
                    tl_ppu.__stwt(Z, 2.5)

        return main

    x_f32 = torch.tensor([3.25, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    y_fp16 = torch.full((8,), 7.0, dtype=torch.float16, device="cuda")
    z_fp16 = torch.full((8,), 7.0, dtype=torch.float16, device="cuda")
    region_cast_kernel()(x_f32, y_fp16, z_fp16)
    expected_y = torch.full((8,), 7.0, dtype=torch.float16, device="cuda")
    expected_y[0] = 1.5
    expected_y[1] = 3.25
    expected_z = torch.full((8,), 7.0, dtype=torch.float16, device="cuda")
    expected_z[0] = 2.5
    torch.testing.assert_close(y_fp16, expected_y, atol=0, rtol=0)
    torch.testing.assert_close(z_fp16, expected_z, atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[1], pass_configs={"tl.enable_lower_ldgstg": True})
    def lower_ldgstg_kernel():
        @T.prim_func
        def main(X: T.Tensor((256,), "bfloat16"), Y: T.Tensor((256,), "bfloat16")):
            with T.Kernel(1, threads=32):
                for i in T.Parallel(256):
                    Y[i] = tl_ppu.__ldcv(X[i]) + tl_ppu.__ldg(X[i])

        return main

    x_bf16 = torch.randn(256, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(lower_ldgstg_kernel()(x_bf16), x_bf16 + x_bf16, atol=1e-2, rtol=1e-2)

    @tilelang.jit(
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_lower_ldgstg_predicated": True, "tl.disable_safe_memory_legalize": True},
    )
    def guarded_ldgstg_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
            with T.Kernel(T.ceildiv(301, 32), threads=32) as bx:
                tx = T.get_thread_binding(0)
                idx = bx * 32 + tx
                if idx < 301:
                    Y[idx] = tl_ppu.__ldcv(X[idx])

        return main

    torch.testing.assert_close(guarded_ldgstg_kernel()(x), x, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_rt_load_across_store_no_stale_read_runtime():
    @tilelang.jit(target="ppu", out_idx=[1, 2])
    def kernel():
        @T.prim_func
        def main(
            A: T.Tensor((32,), "float32"),
            Out1: T.Tensor((32,), "float32"),
            Out2: T.Tensor((32,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                with T.attr(A.data, "tl.ppu_load_cache_policy", "rt"):
                    Out1[tx] = A[tx]
                A[tx] = A[tx] + 10.0
                with T.attr(A.data, "tl.ppu_load_cache_policy", "rt"):
                    Out2[tx] = A[tx]

        return main

    a = torch.arange(32, dtype=torch.float32, device="cuda")
    a_orig = a.clone()
    out1, out2 = kernel()(a)
    torch.testing.assert_close(out1, a_orig, atol=0, rtol=0)
    torch.testing.assert_close(out2, a_orig + 10.0, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_cached_access_validation_and_alignment_runtime():
    # #3: common T.__ldg inside tl_ppu.__stwt with OOB source (301) -> in-bounds dst (320).
    @tilelang.jit(target="ppu", out_idx=[1])
    def ldg_oob_src_kernel():
        @T.prim_func
        def main(X: T.Tensor((301,), "float32"), Y: T.Tensor((320,), "float32")):
            with T.Kernel(10, threads=32) as bx:
                tx = T.get_thread_binding(0)
                idx = bx * 32 + tx
                tl_ppu.__stwt(Y[idx], T.__ldg(X[idx]))

        return main

    x301 = torch.arange(301, dtype=torch.float32, device="cuda") + 1.0
    y320 = ldg_oob_src_kernel()(x301)
    expected320 = torch.zeros(320, dtype=torch.float32, device="cuda")
    expected320[:301] = x301
    torch.testing.assert_close(y320, expected320, atol=0, rtol=0)

    # #4: tail scatter with 17-element index buffer across 32 threads.
    @tilelang.jit(target="ppu")
    def scatter_tail_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            vals: T.Tensor((32,), "float32"),
            Y: T.Tensor((64,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.__stwt(Y[indices[tx]], vals[tx])

        return main

    idx17 = torch.arange(17, dtype=torch.int32, device="cuda") * 3 + 2
    vals32 = torch.arange(32, dtype=torch.float32, device="cuda") + 10.0
    y64 = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    scatter_tail_kernel()(idx17, vals32, y64)
    expected64 = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    expected64[idx17.long()] = vals32[:17]
    torch.testing.assert_close(y64, expected64, atol=0, rtol=0)

    # #5: T.vectorized(4) loop containing tl_ppu.__stwt with invariant value writes all 4 lanes.
    @tilelang.jit(target="ppu", out_idx=[0])
    def vec_store_invariant_kernel():
        @T.prim_func
        def main(Y: T.Tensor((4,), "float32")):
            with T.Kernel(1, threads=1):
                for i in T.vectorized(4):
                    tl_ppu.__stwt(Y[i], 3.5)

        return main

    torch.testing.assert_close(
        vec_store_invariant_kernel()(),
        torch.full((4,), 3.5, dtype=torch.float32, device="cuda"),
        atol=0,
        rtol=0,
    )

    # #6: misaligned explicit slice X[1:5] -> Y[1:5] executes safely via per-lane tail.
    @tilelang.jit(target="ppu")
    def misaligned_slice_kernel():
        @T.prim_func
        def main(X: T.Tensor((16,), "float32"), Y: T.Tensor((16,), "float32")):
            with T.Kernel(1, threads=1):
                v = tl_ppu.__ldcv(X[1:5])
                tl_ppu.__stwt(Y[1:5], v)

        return main

    x16 = torch.arange(16, dtype=torch.float32, device="cuda") + 5.0
    y16 = torch.full((16,), -2.0, dtype=torch.float32, device="cuda")
    misaligned_slice_kernel()(x16, y16)
    expected16 = torch.full((16,), -2.0, dtype=torch.float32, device="cuda")
    expected16[1:5] = x16[1:5]
    torch.testing.assert_close(y16, expected16, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_ppu_cached_access_scatter_alignment_and_cp_async_fallback_runtime():
    # #2: pipeline-managed narrow T.copy with load_cache_policy="cg" and AIU
    # disabled falls back cleanly to SIMT .cg and matches exact values.
    @tilelang.jit(target="ppu", out_idx=[1], pass_configs={"tl.disable_aiu_lower": True})
    def pipeline_narrow_cg_kernel():
        @T.prim_func
        def main(A: T.Tensor((2, 32), "float32"), Out: T.Tensor((2, 32), "float32")):
            with T.Kernel(1, threads=32):
                s = T.alloc_shared((32,), "float32")
                for k in T.Pipelined(2, num_stages=2):
                    T.copy(
                        A[k, 0:32],
                        s,
                        coalesced_width=1,
                        annotations=tl_ppu.copy_annotations(load_cache_policy="cg"),
                    )
                    T.copy(s, Out[k, 0:32])

        return main

    a_cg = torch.arange(64, dtype=torch.float32, device="cuda").reshape(2, 32) + 1.0
    torch.testing.assert_close(pipeline_narrow_cg_kernel()(a_cg), a_cg, atol=0, rtol=0)

    # #4: conditional scatter index preserves valid fallback writes for tx >= 17.
    @tilelang.jit(target="ppu")
    def cond_scatter_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            vals: T.Tensor((32,), "float32"),
            Y: T.Tensor((64,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                dst_idx = T.if_then_else(tx < 17, indices[tx], tx)
                tl_ppu.__stwt(Y[dst_idx], vals[tx])

        return main

    idx17 = torch.arange(17, dtype=torch.int32, device="cuda") + 32
    vals32 = torch.arange(32, dtype=torch.float32, device="cuda") + 100.0
    y64 = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    cond_scatter_kernel()(idx17, vals32, y64)
    expected64 = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    expected64[idx17.long()] = vals32[:17]
    expected64[17:32] = vals32[17:32]
    torch.testing.assert_close(y64, expected64, atol=0, rtol=0)

    # #5: misaligned raw source slice with disable_safe_memory_legalize=True.
    @tilelang.jit(target="ppu", pass_configs={"tl.disable_safe_memory_legalize": True})
    def raw_misaligned_nosafe_kernel():
        @T.prim_func
        def main(X: T.Tensor((16,), "float32"), Y: T.Tensor((16,), "float32")):
            with T.Kernel(1, threads=1):
                tl_ppu.__stwt(Y[0:4], X[1:5])

        return main

    x16 = torch.arange(16, dtype=torch.float32, device="cuda") + 7.0
    y16 = torch.full((16,), -3.0, dtype=torch.float32, device="cuda")
    raw_misaligned_nosafe_kernel()(x16, y16)
    expected16 = torch.full((16,), -3.0, dtype=torch.float32, device="cuda")
    expected16[0:4] = x16[1:5]
    torch.testing.assert_close(y16, expected16, atol=0, rtol=0)

    # #7: invariant branch guarding offsets[tx] inside vectorized cached-load loop.
    @tilelang.jit(target="ppu")
    def inv_guard_offsets_kernel():
        @T.prim_func
        def main(
            offsets: T.Tensor((17,), "int32"),
            X: T.Tensor((32, 4), "float32"),
            Y: T.Tensor((32, 4), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                for v in T.vectorized(4):
                    if tx < 17:  # noqa: SIM102
                        if v < offsets[tx]:
                            Y[tx, v] = tl_ppu.__ldcv(X[tx, v])

        return main

    offsets17 = (torch.arange(17, dtype=torch.int32, device="cuda") % 4) + 1
    x32 = torch.arange(128, dtype=torch.float32, device="cuda").reshape(32, 4) + 1.0
    y32 = torch.full((32, 4), -5.0, dtype=torch.float32, device="cuda")
    inv_guard_offsets_kernel()(offsets17, x32, y32)
    expected32 = torch.full((32, 4), -5.0, dtype=torch.float32, device="cuda")
    for t in range(17):
        lim = int(offsets17[t].item())
        expected32[t, :lim] = x32[t, :lim]
    torch.testing.assert_close(y32, expected32, atol=0, rtol=0)

    # Proactive hardening runtime:
    # (a) vector gather cached load with 17-element index buffer across 32 threads.
    @tilelang.jit(target="ppu", out_idx=[2])
    def vec_gather_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            X: T.Tensor((64, 4), "float32"),
            Y: T.Tensor((32, 4), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.__stwt(Y[tx, 0:4], tl_ppu.__ldcv(X[indices[tx], 0:4]))

        return main

    idx_g = torch.arange(17, dtype=torch.int32, device="cuda") * 2 + 1
    x_g = torch.arange(256, dtype=torch.float32, device="cuda").reshape(64, 4) + 1.0
    y_g = vec_gather_kernel()(idx_g, x_g)
    expected_g = torch.zeros((32, 4), dtype=torch.float32, device="cuda")
    expected_g[:17] = x_g[idx_g.long()]
    torch.testing.assert_close(y_g, expected_g, atol=0, rtol=0)

    # (b) scatter store indexed by tl_ppu.__ldcv(indices[tx]) must not overwrite Y[0].
    @tilelang.jit(target="ppu")
    def cached_scatter_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            vals: T.Tensor((32,), "float32"),
            Y: T.Tensor((64,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.__stwt(Y[tl_ppu.__ldcv(indices[tx])], vals[tx])

        return main

    idx_s = torch.arange(17, dtype=torch.int32, device="cuda") + 10
    vals_s = torch.arange(32, dtype=torch.float32, device="cuda") + 50.0
    y_s = torch.full((64,), -7.0, dtype=torch.float32, device="cuda")
    cached_scatter_kernel()(idx_s, vals_s, y_s)
    expected_s = torch.full((64,), -7.0, dtype=torch.float32, device="cuda")
    expected_s[idx_s.long()] = vals_s[:17]
    torch.testing.assert_close(y_s, expected_s, atol=0, rtol=0)

    # (c) cached vector tail with non-zero elem_offset view (301 elems across 3x128 threads):
    # wholly OOB groups (base >= 304) must not read/write guard sentinels, partial tail
    # fills safe_val / skips OOB lanes, and aligned groups copy verbatim.
    @tilelang.jit(target="ppu")
    def elem_offset_tail_kernel():
        @T.prim_func
        def main(
            X_full: T.Tensor((360,), "float32"),
            Y_full: T.Tensor((360,), "float32"),
            Y_padded: T.Tensor((384,), "float32"),
        ):
            X_view = T.decl_buffer((301,), "float32", data=X_full.data, elem_offset=16)
            Y_view = T.decl_buffer((301,), "float32", data=Y_full.data, elem_offset=16)
            with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
                tx = T.get_thread_binding(0)
                base = bx * 128 + tx * 4
                v = tl_ppu.__ldcv(X_view[base : base + 4])
                tl_ppu.__stwt(Y_view[base : base + 4], v)
                Y_padded[base : base + 4] = v

        return main

    x_full = torch.arange(360, dtype=torch.float32, device="cuda") + 1.0
    y_full = torch.full((360,), -9.0, dtype=torch.float32, device="cuda")
    y_padded = torch.full((384,), -9.0, dtype=torch.float32, device="cuda")
    elem_offset_tail_kernel()(x_full, y_full, y_padded)
    expected_full = torch.full((360,), -9.0, dtype=torch.float32, device="cuda")
    expected_full[16:317] = x_full[16:317]
    torch.testing.assert_close(y_full, expected_full, atol=0, rtol=0)
    expected_padded = torch.zeros((384,), dtype=torch.float32, device="cuda")
    expected_padded[:301] = x_full[16:317]
    torch.testing.assert_close(y_padded, expected_padded, atol=0, rtol=0)

    # (d) LowerLDGSTG predicated pass preserves side-effecting predicates (atomic runs once)
    # while continuing to work for pure predicates on indirect loads.
    ldg_cfg = {
        "tl.enable_lower_ldgstg": True,
        "tl.enable_lower_ldgstg_predicated": True,
    }

    @tilelang.jit(target="ppu", pass_configs=ldg_cfg)
    def ldgstg_atomic_pred_kernel():
        @T.prim_func
        def main(
            cnt: T.Tensor((1,), "int32"),
            idx: T.Tensor((1,), "int32"),
            X: T.Tensor((16,), "float32"),
            Y: T.Tensor((1,), "float32"),
        ):
            with T.Kernel(1, threads=1):
                Y[0] = T.if_then_else(T.atomic_add(cnt[0], 1, return_prev=True) == 0, X[idx[0] % 16], T.float32(0))

        return main

    cnt_a = torch.zeros((1,), dtype=torch.int32, device="cuda")
    idx_a = torch.tensor([21], dtype=torch.int32, device="cuda")
    x_a = torch.arange(16, dtype=torch.float32, device="cuda") + 3.5
    y_a = torch.full((1,), -1.0, dtype=torch.float32, device="cuda")
    ldgstg_atomic_pred_kernel()(cnt_a, idx_a, x_a, y_a)
    assert int(cnt_a.item()) == 1
    torch.testing.assert_close(y_a, x_a[5:6], atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[2], pass_configs=ldg_cfg)
    def ldgstg_pure_pred_kernel():
        @T.prim_func
        def main(
            idx: T.Tensor((1,), "int32"),
            X: T.Tensor((16,), "float32"),
            Y: T.Tensor((32,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                Y[tx] = T.if_then_else(tx < 17, X[idx[0] % 16], T.float32(0))

        return main

    y_pure = ldgstg_pure_pred_kernel()(idx_a, x_a)
    expected_pure = torch.zeros((32,), dtype=torch.float32, device="cuda")
    expected_pure[:17] = x_a[5]
    torch.testing.assert_close(y_pure, expected_pure, atol=0, rtol=0)

    # (e) Cached gather single-access bounds contract (independent of __st*):
    # plain assignment lets common LegalizeSafeMemoryAccess clamp OOB idx[tx] -> 0 and read X[0];
    # callers needing safe_val for the whole gather guard explicitly with `if tx < 17`.
    @tilelang.jit(target="ppu", out_idx=[2])
    def plain_assign_gather_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            X: T.Tensor((64, 4), "float32"),
            Y: T.Tensor((32, 4), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                Y[tx, 0:4] = tl_ppu.__ldcv(X[indices[tx], 0:4])

        return main

    y_plain_g = plain_assign_gather_kernel()(idx_g, x_g)
    expected_plain_g = x_g[0:1].expand(32, 4).clone()
    expected_plain_g[:17] = x_g[idx_g.long()]
    torch.testing.assert_close(y_plain_g, expected_plain_g, atol=0, rtol=0)

    @tilelang.jit(target="ppu", out_idx=[2])
    def explicit_guard_gather_kernel():
        @T.prim_func
        def main(
            indices: T.Tensor((17,), "int32"),
            X: T.Tensor((64, 4), "float32"),
            Y: T.Tensor((32, 4), "float32"),
        ):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                if tx < 17:
                    Y[tx, 0:4] = tl_ppu.__ldcv(X[indices[tx], 0:4])
                else:
                    for v in T.serial(4):
                        Y[tx, v] = T.float32(0)

        return main

    y_guard_g = explicit_guard_gather_kernel()(idx_g, x_g)
    torch.testing.assert_close(y_guard_g, expected_g, atol=0, rtol=0)

    # (f) 32-byte cached vector load with near-INT32_MAX aligned base must not overflow
    # int32 `base + 7 < 100` into the fast path; it must fall through to tail safe_val (0).
    @tilelang.jit(target="ppu", out_idx=[2])
    def vec32_overflow_base_kernel():
        @T.prim_func
        def main(
            offsets: T.Tensor((1,), "int32"),
            X: T.Tensor((100,), "float32"),
            Y: T.Tensor((8,), "float32"),
        ):
            with T.Kernel(1, threads=1):
                base = offsets[0]
                v = tl_ppu.__ldcv(X[base : base + 8])
                tl_ppu.__stwt(Y[0:8], v)

        return main

    ovf_off = torch.tensor([0x7FFFFFFC], dtype=torch.int32, device="cuda")
    x100 = torch.arange(100, dtype=torch.float32, device="cuda") + 1.0
    y_ovf = vec32_overflow_base_kernel()(ovf_off, x100)
    torch.testing.assert_close(y_ovf, torch.zeros((8,), dtype=torch.float32, device="cuda"), atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()
