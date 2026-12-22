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
                tl_ppu.copy(A[bx * 256 : (bx + 1) * 256], frag, load_cache_policy=load_policy)
                tl_ppu.copy(frag, B[bx * 256 : (bx + 1) * 256], store_cache_policy=store_policy)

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
                tl_ppu.copy(A[bx * block : bx * block + block], frag, load_cache_policy="cv")
                tl_ppu.copy(frag, B[bx * block : bx * block + block], store_cache_policy="wt")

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
                tl_ppu.copy(A, s, prefer_instruction="aiu", load_cache_policy=policy, aiu_prefetch=prefetch)
                tl_ppu.copy(s, B, store_cache_policy="wt")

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
def test_ppu_scalar_copy_cache_policy_per_thread_runtime():
    @tilelang.jit(target="ppu", out_idx=[1])
    def kernel():
        @T.prim_func
        def main(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.copy(A[tx], B[tx], load_cache_policy="cv", store_cache_policy="wt")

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
                tl_ppu.copy(A[tx], Out1[tx], load_cache_policy="rt")
                A[tx] = A[tx] + 10.0
                tl_ppu.copy(A[tx], Out2[tx], load_cache_policy="rt")

        return main

    a = torch.arange(32, dtype=torch.float32, device="cuda")
    a_orig = a.clone()
    out1, out2 = kernel()(a)
    torch.testing.assert_close(out1, a_orig, atol=0, rtol=0)
    torch.testing.assert_close(out2, a_orig + 10.0, atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()
