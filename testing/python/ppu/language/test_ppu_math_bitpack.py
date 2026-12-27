"""Codegen and runtime tests for PPU-isolated fast math, NaN min/max, and bit-packing intrinsics."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.ppu as tl_ppu
import tilelang.testing
from tilelang import tvm
from tilelang.engine.lower import lower

_HAS_PPU_CODEGEN = tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True) is not None

pytestmark = pytest.mark.skipif(
    not _HAS_PPU_CODEGEN,
    reason="Requires a build with PPU codegen",
)


def _lower_ppu_source(program, arch="ppu_15"):
    target = tvm.target.Target({"kind": "ppu", "arch": arch})
    with target, tvm.transform.PassContext(opt_level=3):
        return lower(program, target=target, enable_device_compile=False).kernel_source


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_max_min_nan_scalar_and_packed_codegen(dtype):
    @T.prim_func
    def main(
        a: T.Tensor((32,), dtype),
        b: T.Tensor((32,), dtype),
        out_max: T.Tensor((32,), dtype),
        out_min: T.Tensor((32,), dtype),
        a_u32: T.Tensor((16,), "uint32"),
        b_u32: T.Tensor((16,), "uint32"),
        out_pmax: T.Tensor((16,), "uint32"),
        out_pmin: T.Tensor((16,), "uint32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            out_max[tx] = tl_ppu.max_nan(a[tx], b[tx])
            out_min[tx] = tl_ppu.min_nan(a[tx], b[tx])
            if tx < 16:
                pa = T.reinterpret(a_u32[tx], f"{dtype}x2")
                pb = T.reinterpret(b_u32[tx], f"{dtype}x2")
                out_pmax[tx] = T.reinterpret(tl_ppu.max_nan(pa, pb), "uint32")
                out_pmin[tx] = T.reinterpret(tl_ppu.min_nan(pa, pb), "uint32")

    src = _lower_ppu_source(main)
    assert "__hmax_nan(" in src
    assert "__hmin_nan(" in src
    assert "tl::to_uint1(tl::max2_nan(" in src
    assert "tl::to_uint1(tl::min2_nan(" in src
    assert "make_uint1(" in src
    assert ").x" in src
    assert "_reinterpret_tmp" not in src


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_packed_half2_rvalue_shuffle_lane_codegen(dtype):
    @T.prim_func
    def main(
        a_u32: T.Tensor((16,), "uint32"),
        b_u32: T.Tensor((16,), "uint32"),
        out0: T.Tensor((16,), dtype),
        out1: T.Tensor((16,), dtype),
        out_re0: T.Tensor((16,), dtype),
    ):
        with T.Kernel(1, threads=16):
            tx = T.get_thread_binding()
            pa = T.reinterpret(a_u32[tx], f"{dtype}x2")
            pb = T.reinterpret(b_u32[tx], f"{dtype}x2")
            pm = tl_ppu.max_nan(pa, pb)
            out0[tx] = tvm.tirx.Shuffle([pm], [0])
            out1[tx] = tvm.tirx.Shuffle([pm], [1])
            out_re0[tx] = tvm.tirx.Shuffle([pa], [0])

    src = _lower_ppu_source(main)
    expected_native = "__half2" if dtype == "float16" else "__ppu_bfloat162"
    assert f"tl::from_uint1<{expected_native}>(" in src
    assert "&(make_uint1(" not in src
    assert "&(tl::to_uint1(" not in src


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("lanes", [4, 8, 12])
def test_wide_max_min_nan_codegen(dtype, lanes):
    @T.prim_func
    def main(
        a: T.Tensor((lanes,), dtype),
        out_max: T.Tensor((lanes,), dtype),
        out_min: T.Tensor((lanes,), dtype),
    ):
        with T.Kernel(1, threads=1):
            la = T.alloc_local((lanes,), dtype)
            lmax = T.alloc_local((lanes,), dtype)
            lmin = T.alloc_local((lanes,), dtype)
            for i in T.unroll(lanes):
                la[i] = a[i]
            va = la[T.Ramp(0, 1, lanes)]
            lmax[T.Ramp(0, 1, lanes)] = tl_ppu.max_nan(va, 0.0)
            lmin[T.Ramp(0, 1, lanes)] = tl_ppu.min_nan(va, 0.0)
            for i in T.unroll(lanes):
                out_max[i] = lmax[i]
                out_min[i] = lmin[i]

    src = _lower_ppu_source(main)
    assert "tl::max2_nan(" in src
    assert "tl::min2_nan(" in src
    if lanes == 12:
        expected_pack = "tl::pack_float16x4(" if dtype == "float16" else "tl::pack_bfloat16x4("
        assert expected_pack in src


def test_max_min_nan_f32_codegen():
    @T.prim_func
    def main(
        a: T.Tensor((32,), "float32"),
        b: T.Tensor((32,), "float32"),
        out_max: T.Tensor((32,), "float32"),
        out_min: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            out_max[tx] = tl_ppu.max_nan(a[tx], b[tx])
            out_min[tx] = tl_ppu.min_nan(a[tx], b[tx])

    src = _lower_ppu_source(main)
    assert "tl::max_nan_f32(" in src
    assert "tl::min_nan_f32(" in src


def test_fast_math_and_bitpack_codegen():
    @T.prim_func
    def main(
        x: T.Tensor((32,), "float32"),
        y_exp2: T.Tensor((32,), "float32"),
        y_tanh: T.Tensor((32,), "float32"),
        y_rcp: T.Tensor((32,), "float32"),
        u0: T.Tensor((32,), "uint32"),
        u1: T.Tensor((32,), "uint32"),
        i0: T.Tensor((32,), "int32"),
        i1: T.Tensor((32,), "int32"),
        y_perm: T.Tensor((32,), "uint32"),
        y_vmax: T.Tensor((32,), "uint32"),
        y_perm_i32: T.Tensor((32,), "uint32"),
        y_vmax_i32: T.Tensor((32,), "uint32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            y_exp2[tx] = tl_ppu.fast_exp2(x[tx])
            y_tanh[tx] = tl_ppu.fast_tanh(x[tx])
            y_rcp[tx] = T.fast_rcp(x[tx])
            y_perm[tx] = tl_ppu.byte_perm(u0[tx], u1[tx], 0x5410)
            y_vmax[tx] = tl_ppu.vmaxu2(u0[tx], u1[tx])
            y_perm_i32[tx] = tl_ppu.byte_perm(i0[tx], i1[tx], 0x5410)
            y_vmax_i32[tx] = tl_ppu.vmaxu2(i0[tx], i1[tx])

    src = _lower_ppu_source(main)
    assert "tl::fast_exp2(" in src
    assert "tl::fast_tanh(" in src
    assert "tl::fast_rcp(" in src
    assert src.count("__byte_perm(") >= 2
    assert src.count("__vmaxu2(") >= 2


def test_math_bitpack_input_validation():
    f32 = tvm.tirx.Var("f32", "float32")
    f64 = tvm.tirx.Var("f64", "float64")
    f16 = tvm.tirx.Var("f16", "float16")
    f16x2 = tvm.tirx.Var("f16x2", "float16x2")
    bf16x2 = tvm.tirx.Var("bf16x2", "bfloat16x2")
    f16x3 = tvm.tirx.Var("f16x3", "float16x3")
    f32x2 = tvm.tirx.Var("f32x2", "float32x2")
    i32 = tvm.tirx.Var("i32", "int32")
    u32 = tvm.tirx.Var("u32", "uint32")
    i64 = tvm.tirx.Var("i64", "int64")

    with pytest.raises(ValueError, match="scalar 'float32'"):
        tl_ppu.fast_exp2(f16)
    with pytest.raises(ValueError, match="scalar 'float32'"):
        tl_ppu.fast_tanh(f64)
    with pytest.raises(TypeError, match="bool"):
        tl_ppu.byte_perm(True, u32, 0x5410)
    with pytest.raises(ValueError, match="32-bit scalar integer"):
        tl_ppu.byte_perm(f32, u32, 0x5410)
    with pytest.raises(ValueError, match="32-bit scalar integer"):
        tl_ppu.vmaxu2(i64, u32)
    with pytest.raises(ValueError, match="does not support dtype"):
        tl_ppu.max_nan(f64, f64)
    with pytest.raises(ValueError, match="does not support dtype"):
        tl_ppu.min_nan(f32x2, f32x2)
    with pytest.raises(ValueError, match="does not support dtype"):
        tl_ppu.max_nan(f16x3, f16x3)
    with pytest.raises(ValueError, match="Mismatched operand dtypes"):
        tl_ppu.max_nan(f16x2, bf16x2)
    with pytest.raises(ValueError, match="does not support dtype"):
        tl_ppu.max_nan(i32, 1.5)
    with pytest.raises(TypeError, match="bool"):
        tl_ppu.max_nan(f32, True)
    with pytest.raises(TypeError, match="bool"):
        tl_ppu.fast_exp2(True)
    with pytest.raises(TypeError, match="expected PrimExpr"):
        tl_ppu.max_nan("bad", "bad")
    with pytest.raises(TypeError, match="expected PrimExpr"):
        tl_ppu.max_nan(None, None)
    with pytest.raises(TypeError, match="expected int or PrimExpr"):
        tl_ppu.vmaxu2("bad", u32)
    with pytest.raises(ValueError, match="out of 32-bit range"):
        tl_ppu.vmaxu2(1 << 32, u32)
    # Signed 32-bit negative literal masks cleanly to uint32 without TVM ICHECK abort
    neg_vmax = tl_ppu.vmaxu2(-1, u32)
    assert str(neg_vmax.dtype) == "uint32"

    # Python float edge literals (NaN / -Inf) must convert cleanly to float32
    nan_expr = tl_ppu.max_nan(1.0, float("nan"))
    assert str(nan_expr.dtype) == "float32"
    inf_expr = tl_ppu.fast_exp2(float("-inf"))
    assert str(inf_expr.dtype) == "float32"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_max_min_nan_runtime(dtype):
    tl_dtype = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}[dtype]

    @T.prim_func
    def main(
        a: T.Tensor((32,), tl_dtype),
        b: T.Tensor((32,), tl_dtype),
        out_max: T.Tensor((32,), tl_dtype),
        out_min: T.Tensor((32,), tl_dtype),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            out_max[tx] = tl_ppu.max_nan(a[tx], b[tx])
            out_min[tx] = tl_ppu.min_nan(a[tx], b[tx])

    kernel = tilelang.compile(main, out_idx=[2, 3], target="ppu")
    a = torch.randn(32, device="cuda", dtype=dtype)
    b = torch.randn(32, device="cuda", dtype=dtype)
    a[0] = float("nan")
    b[1] = float("nan")
    out_max, out_min = kernel(a, b)
    assert torch.isnan(out_max[0]) and torch.isnan(out_max[1])
    assert torch.isnan(out_min[0]) and torch.isnan(out_min[1])
    torch.testing.assert_close(out_max[2:], torch.maximum(a[2:], b[2:]))
    torch.testing.assert_close(out_min[2:], torch.minimum(a[2:], b[2:]))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_max2_min2_nan_runtime(dtype):
    tl_dtype = "float16" if dtype == torch.float16 else "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor((32,), tl_dtype),
        b: T.Tensor((32,), tl_dtype),
        out_max: T.Tensor((32,), tl_dtype),
        out_min: T.Tensor((32,), tl_dtype),
    ):
        with T.Kernel(1, threads=16):
            tx = T.get_thread_binding()
            a_u32 = T.view(a, shape=(16,), dtype="uint32")
            b_u32 = T.view(b, shape=(16,), dtype="uint32")
            omax_u32 = T.view(out_max, shape=(16,), dtype="uint32")
            omin_u32 = T.view(out_min, shape=(16,), dtype="uint32")
            pa = T.reinterpret(a_u32[tx], f"{tl_dtype}x2")
            pb = T.reinterpret(b_u32[tx], f"{tl_dtype}x2")
            omax_u32[tx] = T.reinterpret(tl_ppu.max_nan(pa, pb), "uint32")
            omin_u32[tx] = T.reinterpret(tl_ppu.min_nan(pa, pb), "uint32")

    kernel = tilelang.compile(main, out_idx=[2, 3], target="ppu")
    a = torch.randn(32, device="cuda", dtype=dtype)
    b = torch.randn(32, device="cuda", dtype=dtype)
    a[0] = float("nan")
    b[3] = float("nan")
    out_max, out_min = kernel(a, b)
    assert torch.isnan(out_max[0]) and torch.isnan(out_max[3])
    assert torch.isnan(out_min[0]) and torch.isnan(out_min[3])
    mask = torch.ones(32, dtype=torch.bool, device="cuda")
    mask[0] = False
    mask[3] = False
    torch.testing.assert_close(out_max[mask], torch.maximum(a[mask], b[mask]))
    torch.testing.assert_close(out_min[mask], torch.minimum(a[mask], b[mask]))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wide_x16_max_min_nan_scalar_broadcast_runtime(dtype):
    tl_dtype = "float16" if dtype == torch.float16 else "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor((16,), tl_dtype),
        out_max: T.Tensor((16,), tl_dtype),
        out_min: T.Tensor((16,), tl_dtype),
    ):
        with T.Kernel(1, threads=1):
            la = T.alloc_local((16,), tl_dtype)
            lmax = T.alloc_local((16,), tl_dtype)
            lmin = T.alloc_local((16,), tl_dtype)
            for i in T.unroll(16):
                la[i] = a[i]
            va = la[T.Ramp(0, 1, 16)]
            lmax[T.Ramp(0, 1, 16)] = tl_ppu.max_nan(va, 0.0)
            lmin[T.Ramp(0, 1, 16)] = tl_ppu.min_nan(va, 0.0)
            for i in T.unroll(16):
                out_max[i] = lmax[i]
                out_min[i] = lmin[i]

    kernel = tilelang.compile(main, out_idx=[1, 2], target="ppu")
    src = kernel.get_kernel_source()
    expected_pack = "tl::pack_float16x4(" if dtype == torch.float16 else "tl::pack_bfloat16x4("
    assert expected_pack in src
    a = torch.linspace(-2.0, 2.0, 16, device="cuda", dtype=dtype)
    a[5] = float("nan")
    out_max, out_min = kernel(a)
    assert torch.isnan(out_max[5]) and torch.isnan(out_min[5])
    mask = torch.ones(16, dtype=torch.bool, device="cuda")
    mask[5] = False
    zeros = torch.zeros_like(a)
    torch.testing.assert_close(out_max[mask], torch.maximum(a[mask], zeros[mask]))
    torch.testing.assert_close(out_min[mask], torch.minimum(a[mask], zeros[mask]))


@tilelang.testing.requires_ppu
def test_fast_exp2_tanh_rcp_and_bitpack_runtime():
    @T.prim_func
    def main(
        x: T.Tensor((32,), "float32"),
        u0: T.Tensor((32,), "uint32"),
        u1: T.Tensor((32,), "uint32"),
        y_exp2: T.Tensor((32,), "float32"),
        y_tanh: T.Tensor((32,), "float32"),
        y_rcp: T.Tensor((32,), "float32"),
        y_perm: T.Tensor((32,), "uint32"),
        y_vmax: T.Tensor((32,), "uint32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            y_exp2[tx] = tl_ppu.fast_exp2(x[tx])
            y_tanh[tx] = tl_ppu.fast_tanh(x[tx])
            y_rcp[tx] = T.fast_rcp(x[tx])
            y_perm[tx] = tl_ppu.byte_perm(u0[tx], u1[tx], 0x5410)
            y_vmax[tx] = tl_ppu.vmaxu2(u0[tx], u1[tx])

    kernel = tilelang.compile(main, out_idx=[3, 4, 5, 6, 7], target="ppu")
    x = torch.linspace(-3.0, 3.0, 32, device="cuda", dtype=torch.float32) + 0.13
    u0 = torch.tensor([0x12345678 + i for i in range(32)], device="cuda", dtype=torch.uint32)
    u1 = torch.tensor([0x9ABCDEF0 - i * 3 for i in range(32)], device="cuda", dtype=torch.uint32)
    y_exp2, y_tanh, y_rcp, y_perm, y_vmax = kernel(x, u0, u1)

    torch.testing.assert_close(y_exp2, torch.exp2(x), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_tanh, torch.tanh(x), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(y_rcp, 1.0 / x, rtol=1e-5, atol=1e-5)

    u0_i = u0.cpu().to(torch.int64)
    u1_i = u1.cpu().to(torch.int64)
    exp_perm = ((u0_i & 0xFFFF) | ((u1_i & 0xFFFF) << 16)).to(torch.uint32).cuda()
    lo_max = torch.maximum(u0_i & 0xFFFF, u1_i & 0xFFFF)
    hi_max = torch.maximum((u0_i >> 16) & 0xFFFF, (u1_i >> 16) & 0xFFFF)
    exp_vmax = (lo_max | (hi_max << 16)).to(torch.uint32).cuda()
    assert torch.equal(y_perm, exp_perm)
    assert torch.equal(y_vmax, exp_vmax)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_half2_rvalue_shuffle_lane_runtime(dtype):
    tl_dtype = "float16" if dtype == torch.float16 else "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor((32,), tl_dtype),
        b: T.Tensor((32,), tl_dtype),
        out_max0: T.Tensor((16,), tl_dtype),
        out_max1: T.Tensor((16,), tl_dtype),
        out_a0: T.Tensor((16,), tl_dtype),
    ):
        with T.Kernel(1, threads=16):
            tx = T.get_thread_binding()
            a_u32 = T.view(a, shape=(16,), dtype="uint32")
            b_u32 = T.view(b, shape=(16,), dtype="uint32")
            pa = T.reinterpret(a_u32[tx], f"{tl_dtype}x2")
            pb = T.reinterpret(b_u32[tx], f"{tl_dtype}x2")
            pm = tl_ppu.max_nan(pa, pb)
            out_max0[tx] = tvm.tirx.Shuffle([pm], [0])
            out_max1[tx] = tvm.tirx.Shuffle([pm], [1])
            out_a0[tx] = tvm.tirx.Shuffle([pa], [0])

    kernel = tilelang.compile(main, out_idx=[2, 3, 4], target="ppu")
    a = torch.randn(32, device="cuda", dtype=dtype)
    b = torch.randn(32, device="cuda", dtype=dtype)
    a[0] = float("nan")
    b[3] = float("nan")
    out_max0, out_max1, out_a0 = kernel(a, b)
    assert torch.isnan(out_max0[0])
    assert torch.isnan(out_max1[1])
    torch.testing.assert_close(out_max0[1:], torch.maximum(a[2::2], b[2::2]))
    mask1 = torch.ones(16, dtype=torch.bool, device="cuda")
    mask1[1] = False
    torch.testing.assert_close(out_max1[mask1], torch.maximum(a[1::2][mask1], b[1::2][mask1]))
    assert torch.isnan(out_a0[0])
    torch.testing.assert_close(out_a0[1:], a[2::2])


if __name__ == "__main__":
    tilelang.testing.main()
