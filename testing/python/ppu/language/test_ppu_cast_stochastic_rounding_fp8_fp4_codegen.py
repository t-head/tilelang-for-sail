"""FP8 / FP4 stochastic rounding helper dispatch on the PPU backend.

Extends the f16/bf16 source-inspection mirror in
test_ppu_cast_stochastic_rounding.py to the narrow formats: with loop-invariant
rbits the vectorized f32 -> e4m3 / e5m2 / e2m1 rs casts must dispatch to the
x1 / x2 / x4 software helpers (lanes per thread = M // threads), following the
PTX cvt.rs operand packing. Numerical correctness of every path is covered by
test_ppu_cast_stochastic_rounding_numeric.py.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET

_PPU = _PPU_TARGET()
TARGET = tvm.target.Target(_PPU) if _PPU is not None else None

TAGS = {"float8_e4m3fn": "e4m3", "float8_e5m2": "e5m2", "float4_e2m1fn": "e2m1"}


def _make_rs_prim_func(target_dtype: str, M: int, threads: int = 128):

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
@pytest.mark.parametrize("target_dtype", list(TAGS))
@pytest.mark.parametrize("M,width", [(128, 1), (256, 2), (512, 4)])
def test_ppu_cast_rs_fp8_fp4_dispatch(target_dtype, M, width):
    with TARGET:
        artifact = tilelang.lower(_make_rs_prim_func(target_dtype, M), target=TARGET)

    tag = TAGS[target_dtype]
    expected = f"__tl_cvt_f32x{width}_to_{tag}x{width}_rs_sat"
    assert expected in artifact.kernel_source
    # The selected width must be the only rs helper shape emitted for this format.
    for other in (1, 2, 4):
        if other != width:
            assert f"__tl_cvt_f32x{other}_to_{tag}x{other}_rs_sat" not in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()
