"""Bit-exact runtime tests for PPU stochastic rounding (round='rs').

Complements the source-inspection mirror in test_ppu_cast_stochastic_rounding.py:
the reference model below is written from the PTX ISA description of
cvt.rs.satfinite in float64, independently of the bit-twiddling in
src/tl_templates/ppu/cast_stochastic_rounding.h. It covers all five destination
formats on the scalar (x1) and packed (x2/x4) helper paths:
  * carry rule: round toward zero onto the destination grid, then carry when
    top_k(discarded fraction) + random >= 2^k;
  * subnormal boundaries, saturation (overflow / +-Inf -> sign-preserved
    MAX_NORM) and NaN codes (f16/bf16 0x7FFF, fp8 0x7F, e2m1 +MAX_NORM);
  * per-lane rbits slices follow the instruction's operand packing, so swapped
    random fields change the result and are caught by asymmetric patterns.
"""

import functools

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing

# mantissa bits, min normal, bias, MAX_NORM code, canonical NaN code, random bits, code width
FMT = {
    "float16": (10, 2.0**-14, 15, 0x7BFF, 0x7FFF, 13, 16),
    "bfloat16": (7, 2.0**-126, 127, 0x7F7F, 0x7FFF, 16, 16),
    "float8_e4m3fn": (3, 2.0**-6, 7, 0x7E, 0x7F, 16, 8),
    "float8_e5m2": (2, 2.0**-14, 15, 0x7B, 0x7F, 16, 8),
    "float4_e2m1fn": (1, 2.0**0, 1, 0x7, 0x7, 8, 4),
}

EDGE = [
    0x00000000,
    0x80000000,
    0x00000001,
    0x80000001,
    0x007FFFFF,
    0x807FFFFF,  # +-0, f32 subnormals
    0x337FFFFF,
    0x33800000,
    0x33800001,
    0xB3800000,  # around f16 min subnormal 2^-24
    0x33000000,
    0x33000001,
    0xB3000000,
    0x32FFFFFF,  # 2^-25 (p_up = 0.5), just below
    0x2F800000,
    0x2F800001,
    0x2A800000,  # 2^-30, 2^-45: f16 subnormal, remainder beyond 13 bits
    0x387FFFFF,
    0x38800000,
    0x38800001,
    0xB8800000,  # around f16 min normal 2^-14
    0x3F7FFFFF,
    0x3F7FFE00,
    0x3F800000,
    0x3F801000,
    0x3F800FFF,
    0x3F801001,
    0xBF801000,  # 1.0, f16 midpoint
    0x3F808000,
    0x3F808001,
    0x3F807FFF,
    0xBF808000,  # bf16 midpoint 1 + 2^-8
    0x40000000,
    0x40000001,
    0x40000400,  # 2.0, f16 midpoint 2 + 2^-10
    0x3F880000,
    0x3F880001,
    0x3F87FFFF,  # e4m3 / e2m1 midpoints near 1.0
    0x3FA00000,
    0x3FA00001,
    0x3F9FFFFF,  # e2m1 midpoint 1.25
    0x3F400000,
    0x3F5FFFFF,
    0x3F400001,  # 0.75: e2m1 midpoint between 0.5 and 1.0
    0x3F000000,
    0x3EFFFFFE,
    0x3F000001,  # 0.5 and just below: e2m1 subnormal grid
    0x30800000,
    0x307FFFFF,
    0x30400000,  # 2^-9 (e4m3 min subnormal), just below, 2^-10 (p = 0.5)
    0x38800000,
    0x387FFFFF,  # 2^-15 (e5m2 min subnormal is 2^-16), e5m2 min normal 2^-14
    0x3C800000,
    0x3C7FFFFF,
    0x3C400000,  # e4m3 min normal 2^-6, just below, 2^-7
    0x43E00000,
    0x43E10000,
    0x43E20000,
    0x43FF0000,  # e4m3: 448 (MAX_NORM), 456, 464, 510
    0x44000000,
    0x43FFFFFF,
    0xC3E00000,  # 512, 480, -448
    0x47600000,
    0x47680000,
    0x47700000,  # e5m2: 57344 (MAX_NORM), 59392, 61440
    0x477FFFFF,
    0x47800000,
    0x47600001,  # 65535, 65536, 57344 + 1 ulp
    0x40C00000,
    0x40A00000,
    0x40E00000,
    0x41000000,
    0x40BFFFFF,  # e2m1: 6, 5, 7, 8, 5.999
    0x40400000,
    0x40600000,
    0x40200000,  # e2m1: 3, 3.5, 2.5
    0x477FDFFF,
    0x477FE000,
    0x477FE001,
    0x477FFF00,
    0x477FF000,
    0x477FFFFF,  # f16 65504 .. 65519.99
    0xC77FE000,
    0xC77FF000,
    0x47800000,
    0x7E967699,
    0xFF7FFFFF,  # 65536, 1e39, -f32max
    0x7F7EFFFF,
    0x7F7F0000,
    0x7F7FFFFF,
    0xFF7FFFFF,  # bf16 max, f32 max (carries to inf -> clamp)
    0x7F000000,
    0x7F000001,
    0x00800000,  # 2^127, min normal f32
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0xFFC00000,
    0x7F800001,
    0x7FFFFFFF,  # Inf / NaN
    0x3EAAAAAB,
    0xBEAAAAAB,  # +-1/3
]

# Asymmetric patterns: the per-lane fields differ, so a swapped f/e/b/a slice
# changes the rounded result. All-zero / all-one pin the carry rule endpoints.
RBITS_PATTERNS = [
    0x00000000,
    0xFFFFFFFF,
    0xA5A5C3C3,
    0x12345678,
    0xEDCBA987,
    0x0000FFFF,
    0xFFFF0000,
    0x000000FF,
    0x00FF0000,
]

# (rbits mode, M, threads): lanes per thread = M // threads for invariant rbits.
CONFIGS = [
    ("per_element", 128, 128),
    ("scalar", 128, 128),
    ("scalar", 256, 128),
    ("scalar", 512, 128),
    ("scalar", 1024, 128),
]


def _make_kernel(dtype, M, threads, rbits_mode):
    # float4 results are reinterpreted to uint8 per element: torch's packed
    # Float4_e2m1fn_x2 output cannot be read back element-wise.
    out_dtype = "uint8" if dtype == "float4_e2m1fn" else dtype

    @T.prim_func
    def main(A: T.Tensor((M,), "float32"), R: T.Tensor((M,), "int32"), B: T.Tensor((M,), out_dtype)):
        with T.Kernel(1, threads=threads):
            A_local = T.alloc_fragment((M,), "float32")
            Q = T.alloc_fragment((M,), dtype)
            B_local = T.alloc_fragment((M,), out_dtype)
            T.copy(A, A_local)
            if rbits_mode == "per_element":
                R_local = T.alloc_fragment((M,), "int32")
                T.copy(R, R_local)
                for i in T.Parallel(M):
                    Q[i] = T.cast(A_local[i], dtype, round="rs", rbits=R_local[i])
            else:  # loop-invariant rbits -> packed lowering; lanes read their slice of rbits
                r = T.alloc_fragment((1,), "int32")
                r[0] = R[0]
                for i in T.Parallel(M):
                    Q[i] = T.cast(A_local[i], dtype, round="rs", rbits=r[0])
            for i in T.Parallel(M):
                B_local[i] = T.reinterpret(Q[i], out_dtype) if out_dtype != dtype else Q[i]
            T.copy(B_local, B)

    return main


@functools.lru_cache(maxsize=None)
def _compile(dtype, M, threads, rbits_mode):
    return tilelang.compile(_make_kernel(dtype, M, threads, rbits_mode), out_idx=[2], target="ppu")


def _run(dtype, M, threads, rbits_mode, x_bits, rbits_bits):
    kernel = _compile(dtype, M, threads, rbits_mode)
    a = torch.tensor(x_bits, dtype=torch.int64).to(torch.int32).view(torch.float32).cuda()
    r = torch.tensor(rbits_bits, dtype=torch.int64).to(torch.int32).cuda()
    out = kernel(a, r).cpu()
    return out.view(torch.uint8 if out.element_size() == 1 else torch.uint16).to(torch.int64)


def rbits_slice(rbits, dtype, lanes):
    """Random bits seen by element i for the helper shape selected by `lanes` per thread."""
    k = FMT[dtype][5]
    if lanes == 1:  # x1 helper: every element reads the low bits of its own rbits
        return rbits & ((1 << k) - 1)
    i = torch.arange(rbits.numel(), dtype=torch.int64)
    pos = i % 4 if lanes >= 4 else i % 2  # f, e, b, a within a cvt.rs x4 / x2 group
    if dtype in ("float16", "bfloat16"):
        shift = torch.where(pos % 2 == 1, 16, 0)  # f -> low half, e -> high half
    elif dtype.startswith("float8"):
        shift = torch.where(pos >= 2, 16, 0)  # f, e -> low half; b, a -> high half
    else:  # e2m1: f [7:0], e [23:16], b [15:8], a [31:24]
        shift = torch.tensor([0, 16, 8, 24], dtype=torch.int64)[pos]
    return (rbits >> shift) & ((1 << k) - 1)


def ref_rs(x_u32, rbits, dtype, lanes):
    mant, min_normal, bias, max_norm, nan_code, k, width = FMT[dtype]
    exp_field = (x_u32 >> 23) & 0xFF
    sign_bit = (x_u32 >> 31) & 1
    x = x_u32.to(torch.int32).view(torch.float32).to(torch.float64)
    ax = x.abs()
    e = exp_field - 127
    sub_step = torch.full_like(ax, 2.0 ** (1 - bias - mant))
    normal_in = (exp_field > 0) & (ax >= min_normal)
    step = torch.where(normal_in, torch.pow(2.0, (e - mant).to(torch.float64)), sub_step)
    q = ax / step  # position on the destination grid (exact in float64)
    t = torch.floor(q)
    frac = q - t
    top = torch.floor(frac * (1 << k))  # the random value is added to the top k bits
    rand = rbits_slice(rbits, dtype, lanes).to(torch.float64)
    carry = (top + rand) >= (1 << k)
    qv = (t + carry.to(torch.float64)).to(torch.int64)
    code = torch.where(normal_in, ((e + bias - 1) << mant) + qv, qv)
    code = torch.where(code > max_norm, torch.full_like(code, max_norm), code)
    isnan, isinf = torch.isnan(x), torch.isinf(x)
    code[isnan] = nan_code
    code[isinf] = max_norm
    code[~isnan] |= sign_bit[~isnan] << (width - 1)
    return code


def _input_sets(n):
    edge = (EDGE * (n // len(EDGE) + 1))[:n]
    full = torch.randint(-(2**31), 2**31, (n,), dtype=torch.int64)
    typ = (torch.randn(n) * torch.pow(2.0, torch.randint(-12, 12, (n,)))).to(torch.float32).view(torch.int32).to(torch.int64)
    return {
        "edge": torch.tensor(edge, dtype=torch.int64),
        "random-full": full & 0xFFFFFFFF,
        "random-typical": typ & 0xFFFFFFFF,
    }


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", list(FMT))
@pytest.mark.parametrize("mode,M,threads", CONFIGS)
def test_ppu_cast_rs_bit_exact(dtype, mode, M, threads):
    torch.manual_seed(0)
    lanes = M // threads if mode == "scalar" else 1
    for name, xb in _input_sets(M).items():
        if mode == "scalar":
            patterns = [(f"rbits=0x{p:08X}", torch.full((M,), p, dtype=torch.int64)) for p in RBITS_PATTERNS]
        else:
            patterns = [("rbits=random", torch.randint(-(2**31), 2**31, (M,), dtype=torch.int64) & 0xFFFFFFFF)]
            patterns += [(f"rbits=0x{p:08X}", torch.full((M,), p, dtype=torch.int64)) for p in RBITS_PATTERNS[:4]]
        for label, rs in patterns:
            got = _run(dtype, M, threads, mode, xb.tolist(), rs.tolist())
            exp = ref_rs(xb, rs, dtype, lanes)
            bad = (got != exp).nonzero().flatten()
            assert len(bad) == 0, (
                f"{dtype} {mode} M={M} lanes={lanes} {name} {label}: {len(bad)}/{M} mismatches, "
                f"first i={bad[0].item()} x=0x{xb[bad[0]].item():08X} "
                f"got=0x{got[bad[0]].item():X} exp=0x{exp[bad[0]].item():X}"
            )


# +-Inf, NaN, +-f32max (overflow), +-0 with all-one rbits: saturation keeps the
# sign, NaN maps to the destination code, zero never carries.
SPECIAL_X = [0x7F800000, 0xFF800000, 0x7FC00000, 0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x80000000]


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", list(FMT))
def test_ppu_cast_rs_special_values(dtype):
    _, _, _, max_norm, nan_code, _, width = FMT[dtype]
    sign = 1 << (width - 1)
    expected = [max_norm, max_norm | sign, nan_code, max_norm, max_norm | sign, 0, sign]
    M = 128
    x = (SPECIAL_X * (M // len(SPECIAL_X) + 1))[:M]
    exp = torch.tensor((expected * (M // len(expected) + 1))[:M], dtype=torch.int64)
    got = _run(dtype, M, 128, "scalar", x, [0xFFFFFFFF] * M)
    assert torch.equal(got, exp), f"{dtype} special values: got={got[:7].tolist()} exp={expected}"


# Midpoint unbiasedness: x halfway between two grid points rounds up with p = 0.5.
MIDPOINTS = [
    ("float16", 0x3F801000, 0x3C01),
    ("bfloat16", 0x3F808000, 0x3F81),
    ("float8_e4m3fn", 0x3F880000, 0x39),
    ("float8_e5m2", 0x3F900000, 0x3D),
    ("float4_e2m1fn", 0x3FA00000, 0x3),
]


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype,midpoint,hi", MIDPOINTS)
def test_ppu_cast_rs_midpoint_unbiased(dtype, midpoint, hi):
    torch.manual_seed(0)
    M = 1024
    rs = torch.randint(-(2**31), 2**31, (M,), dtype=torch.int64) & 0xFFFFFFFF
    got = _run(dtype, M, 128, "per_element", [midpoint] * M, rs.tolist())
    mant_mask = (1 << FMT[dtype][0]) - 1
    n_up = int(((got & mant_mask) == (hi & mant_mask)).sum())
    assert 400 <= n_up <= 624, f"{dtype} midpoint p_up = {n_up / M:.3f} (expected 0.5 +- 3sigma)"


if __name__ == "__main__":
    tilelang.testing.main()
