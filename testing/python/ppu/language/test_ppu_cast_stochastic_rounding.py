"""Stochastic rounding (round='rs') float32 -> float16 / bfloat16 casts on the PPU backend.

Mirror of the `rs` f16/bf16 codegen cases in
testing/python/language/test_tilelang_cast_rounding.py (upstream #2735). The
upstream cases are gated on CUDA and lower for sm_100a. PPU has no cvt.rs
instruction, so the same kernels are lowered for the PPU target and the
generated source is checked against the software helpers
tl::__tl_cvt_f32x{1,2}_to_{f16,bf16}x{1,2}_rs_sat.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET

_PPU = _PPU_TARGET()
TARGET = tvm.target.Target(_PPU) if _PPU is not None else None


def _make_rs_prim_func(target_dtype: str, M: int = 128, threads: int = 128):

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits = T.alloc_fragment((1,), "int32")
            T.copy(A, A_local)
            rbits[0] = T.int32(0x12345678)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits[0])
            T.copy(B_local, B)

    return main


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x1_to_f16x1_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x1_to_bf16x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_codegen(target_dtype, expected):
    with TARGET:
        artifact = tilelang.lower(_make_rs_prim_func(target_dtype), target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x2_to_f16x2_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x2_to_bf16x2_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_packed_codegen(target_dtype, expected):
    with TARGET:
        artifact = tilelang.lower(_make_rs_prim_func(target_dtype, M=256), target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x1_to_f16x1_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x1_to_bf16x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_per_element_rbits_codegen(target_dtype, expected):
    M = 128

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits = T.alloc_fragment((M,), "uint32")
            T.copy(A, A_local)
            for i in T.Parallel(M):
                rbits[i] = T.uint32(0x12345678)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits[i])
            T.copy(B_local, B)

    with TARGET:
        artifact = tilelang.lower(main, target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("target_dtype", ["float16", "bfloat16"])
def test_ppu_cast_rs_fp16_bf16_rejects_sat_false(target_dtype):
    M = 256

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            T.copy(A, A_local)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", sat=False, rbits=T.uint32(0x12345678))
            T.copy(B_local, B)

    with TARGET, pytest.raises(Exception, match="sat=false is not supported"):
        tilelang.lower(main, target=TARGET)


if __name__ == "__main__":
    tilelang.testing.main()
