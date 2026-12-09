"""`round` validation as a (source, destination, mode) combination on the PPU backend.

Mirror of the unsupported-combination cases in
testing/python/language/test_tilelang_cast_rounding.py. The PPU cast lowering
validates the requested rounding mode before its conversion branches, so a
vectorized branch can never silently drop a `round` it cannot honour.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET

_UNSUPPORTED_COMBINATION = "is not supported for a cast from"
_RS_RBITS = T.uint32(0x12345678)


def _target():
    """Resolve the board target at test time; `requires_ppu` skips these tests
    on machines without a PPU, so the detection never runs there."""
    return tvm.target.Target(_PPU_TARGET())


def _vectorized_cast_kernel(src_dtype, dst_dtype, *, round_mode, rbits=None):
    """`rbits` is only passed when the caller asks for it: the frontend rejects it for
    every mode but 'rs', and a cast rejected there never reaches the backend check
    these tests are about."""

    @T.prim_func
    def main(A: T.Tensor[(8,), src_dtype], B: T.Tensor[(8,), dst_dtype]):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(8):
                if round_mode is None:
                    B[i] = T.cast(A[i], dst_dtype)
                elif rbits is None:
                    B[i] = T.cast(A[i], dst_dtype, round=round_mode)
                else:
                    B[i] = T.cast(A[i], dst_dtype, round=round_mode, rbits=rbits)

    return main


@tilelang.testing.requires_ppu
def test_ppu_cast_rs_rejected_for_non_f32_source_in_a_vectorized_loop():
    """The vectorized branches must not drop `round` that they cannot honour.

    `round` and its `rbits` operand have a PTX lowering only for an f32 source. Every
    other source dtype reaches a vectorized branch that emits the plain conversion
    helper and returns, before the rejection at the end of the cast lowering is
    reached -- so the request was dropped silently: the output was bit-identical to a
    plain round-to-nearest cast for every seed, while the same cast written in a
    scalar loop was rejected.
    """
    target = _target()
    with target, pytest.raises(Exception, match=_UNSUPPORTED_COMBINATION):
        tilelang.lower(_vectorized_cast_kernel("float16", "float8_e4m3fn", round_mode="rs", rbits=_RS_RBITS), target=target)


@tilelang.testing.requires_ppu
def test_ppu_cast_rs_rejected_for_f32_to_e8m0():
    """f32 -> E8M0 is an f32 source, but its helper takes no rounding argument.

    The E8M0 conversions round towards +infinity unconditionally, so `round` has to
    be refused for that pair as well rather than dropped by the branch.
    """
    target = _target()
    with target, pytest.raises(Exception, match=_UNSUPPORTED_COMBINATION):
        tilelang.lower(_vectorized_cast_kernel("float32", "float8_e8m0fnu", round_mode="rs", rbits=_RS_RBITS), target=target)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("round_mode", ["rn", "rz", "rp", "rm"])
def test_ppu_cast_rejected_for_a_mode_without_a_lowering(round_mode):
    """FP8 conversions reject deterministic rounding modes without a lowering.

    The frontend accepts rn/rz/rp/rm (without `rbits`), so the backend has to say which
    combinations it can actually lower -- adding one later means listing it in the
    table together with its lowering.
    """
    target = _target()
    with target, pytest.raises(Exception, match=_UNSUPPORTED_COMBINATION):
        tilelang.lower(_vectorized_cast_kernel("float32", "float8_e4m3fn", round_mode=round_mode), target=target)


@tilelang.testing.requires_ppu
def test_ppu_cast_rs_supported_combination_still_lowers():
    """Control: the f32 -> fp8 stochastic combination keeps its packed lowering."""
    target = _target()
    with target:
        artifact = tilelang.lower(_vectorized_cast_kernel("float32", "float8_e4m3fn", round_mode="rs", rbits=_RS_RBITS), target=target)

    assert "_rs_sat" in artifact.kernel_source, artifact.kernel_source


@tilelang.testing.requires_ppu
def test_ppu_cast_vectorized_without_round_still_lowers():
    """Control: the same vectorized cast with no rounding mode is unaffected."""
    target = _target()
    with target:
        artifact = tilelang.lower(_vectorized_cast_kernel("float16", "float8_e4m3fn", round_mode=None), target=target)

    assert "__tl_cvt_half2_to_fp8x2" in artifact.kernel_source, artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()
