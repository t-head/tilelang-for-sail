"""Round-to-nearest-even float32 -> tfloat32 cast on the PPU backend (upstream #3714).

PPU has no `cvt.rn.tf32.f32` instruction; the cast lowers to the software
`__tl_cvt_f32_to_tf32_rn<sat>` helper in the PPU templates, for the scalar and
the 8-lane vector form alike.
"""

import numpy as np
import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


def _tf32_rn_kernel(lanes, sat):
    @T.prim_func
    def main(A: T.Tensor((lanes,), T.float32), B: T.Tensor((lanes,), T.float32)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(lanes):
                B[i] = T.cast(T.cast(A[i], T.tfloat32, round="rn", sat=sat), T.float32)

    return main


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("lanes", [1, 8])
@pytest.mark.parametrize("sat", [False, True])
def test_tf32_rn_cast(sat, lanes):
    # Ties with even/odd retained significands, signs, zeros and overflow.
    bits = [
        0x3F801000,
        0x3F803000,
        0xBF801000,
        0xBF803000,
        0x3F800FFF,
        0x3F801001,
        0,
        0x80000000,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x7F800000,
        0xFF800000,
        0x3F800000,
        0xBF800000,
        0x7F7FE000,
        0xFF7FE000,
    ]
    largest = 0x7F7FE000 if sat else 0x7F800000
    expected = [
        0x3F800000,
        0x3F804000,
        0xBF800000,
        0xBF804000,
        0x3F800000,
        0x3F802000,
        0,
        0x80000000,
        largest,
        largest | 0x80000000,
        largest,
        largest | 0x80000000,
        0x3F800000,
        0xBF800000,
        0x7F7FE000,
        0xFF7FE000,
    ]
    a = torch.tensor(bits, dtype=torch.uint32, device="cuda").view(torch.float32)
    b = torch.empty_like(a)
    kernel = tilelang.compile(_tf32_rn_kernel(len(bits), sat), target="ppu")
    kernel(a, b)
    assert torch.equal(b.view(torch.uint32), torch.tensor(expected, dtype=torch.uint32, device="cuda"))


def _ref_tf32_rn_bits(x_bits, sat):
    """f32 --RTNE--> tf32 carrier (23 -> 10 mantissa bits, ties-to-even) --re-expanded--> f32 bits."""
    b = x_bits.astype(np.uint64)
    exp0 = (b >> 23) & 0xFF
    mant = b & 0x7FFFFF
    is_nan = (exp0 == 0xFF) & (mant != 0)

    q = np.rint(mant.astype(np.float64) / 8192.0).astype(np.int64)  # ties-to-even
    exp = exp0 + (q == 1024).astype(np.int64)  # a carry out of the mantissa bumps the exponent
    q = np.where(q == 1024, 0, q)

    sign = b & 0x80000000
    out = sign | (exp.astype(np.uint64) << 23) | (q.astype(np.uint64) << 13)
    out = np.where(is_nan, 0x7FFFE000, out)  # canonical NaN carrier expanded
    if sat:
        # cvt.rn.satfinite: Inf and every finite value that rounded into
        # overflow become the largest finite tf32; NaN stays NaN.
        ovf = (exp == 0xFF) & ~is_nan
        out = np.where(ovf, sign | 0x7F7FE000, out)
    return out.astype(np.uint32)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("lanes", [1, 8])
@pytest.mark.parametrize("sat", [False, True])
def test_tf32_rn_cast_edge_and_random_bits(sat, lanes):
    # ±0, ±1, ±Inf, quiet NaN, largest finite, subnormals/minimum normal, carry
    # into the exponent, exact ties with an even and an odd retained significand.
    edge_bits = np.array(
        [
            0x00000000,
            0x80000000,
            0x3F800000,
            0xBF800000,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0xFFC00000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x40490FDB,
            0x007FFFFF,
            0x00800000,
            0x80800000,
            0x7F7FFF01,
            0xFF7FFF01,
            0x7F7FFC01,
            0xFF7FFC01,
            0x3F800000 | 0x1000,
            0x3F802000 | 0x1000,
            0x3F806000 | 0x0FFF,
            0x3F806000 | 0x1001,
        ],
        dtype=np.uint32,
    )
    rng = np.random.default_rng(20261125)
    random_bits = rng.integers(0, 2**32, size=74, dtype=np.uint64).astype(np.uint32)
    xb = np.concatenate([edge_bits, random_bits]).reshape(-1, lanes)

    # The vector form casts `lanes` elements per instruction; feed it whole groups.
    kernel = tilelang.compile(_tf32_rn_kernel(lanes, sat), out_idx=[1], target="ppu")
    got = np.concatenate([kernel(torch.from_numpy(group).to("cuda")).cpu().numpy() for group in xb.view(np.float32)])
    ref = _ref_tf32_rn_bits(xb.reshape(-1), sat)
    mism = np.nonzero(got.view(np.uint32) != ref)[0]
    assert mism.size == 0, [(hex(int(xb.reshape(-1)[i])), hex(int(got.view(np.uint32)[i])), hex(int(ref[i]))) for i in mism[:8]]
    assert f"__tl_cvt_f32_to_tf32_rn<{str(sat).lower()}>" in kernel.get_kernel_source()


if __name__ == "__main__":
    tilelang.testing.main()
