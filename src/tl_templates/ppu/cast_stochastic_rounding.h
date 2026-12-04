#pragma once

// Stochastic rounding (round='rs') for float32 -> float16 / bfloat16 / float8 /
// float4 casts.
//
// PPU has no cvt.rs instruction, so these helpers reproduce the contract of PTX
// cvt.rs.satfinite (PTX ISA, "cvt": ".rs" and ".satfinite") in software:
//
//   * The result is one of the two neighbours of the source in the destination
//     format. The upper one is chosen when adding the random bits to the
//     discarded significand bits carries out, i.e. with probability equal to
//     the discarded fraction truncated to the width of the random value.
//   * float16 consumes 13 random bits per lane, bfloat16 / e4m3 / e5m2 16 and
//     e2m1 8. The packed helpers mirror the operand packing of the instruction:
//     lane .x maps to operand f, .y to e, .z to b and .w to a. f16x2 / bf16x2
//     give f bits [k-1:0] and e bits [15+k:16]; e4m3x4 / e5m2x4 give f and e
//     bits [15:0] and b and a bits [31:16]; e2m1x4 gives f [7:0], e [23:16],
//     b [15:8] and a [31:24].
//   * .satfinite: values that round past the largest finite value (and +-Inf)
//     saturate to the sign-preserved largest finite value; NaN converts to a
//     NaN of the destination, 0x7FFF for f16 / bf16 and 0x7F for e4m3 / e5m2
//     (e2m1 has none and yields +MAX_NORM).

// hgcc compiles against the PPU SDK headers (hggc_fp16.h provides __half2 /
// half2, hggc_fp8.h the __hg_fp8*_storage_t types); cuda_fp16.h is not on its
// include path.
#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include <hggc_fp8.h>

namespace tl {
namespace detail {

// Destination formats: exponent / mantissa widths, the magnitude encoding of
// the largest finite value and of the NaN produced for NaN inputs (both
// without sign bit), and the number of random bits the instruction consumes.
// PTX only promises "a NaN" for .satfinite; kNaNCode is what the NVIDIA
// instruction returns (0x7FFF for bf16 as well, not 0x7FC0).
struct RsF16 {
  static constexpr unsigned kExpBits = 5, kMantBits = 10;
  static constexpr unsigned kMaxNorm = 0x7BFF, kNaNCode = 0x7FFF;
  static constexpr unsigned kRandBits = 13;
};
struct RsBf16 {
  static constexpr unsigned kExpBits = 8, kMantBits = 7;
  static constexpr unsigned kMaxNorm = 0x7F7F, kNaNCode = 0x7FFF;
  static constexpr unsigned kRandBits = 16;
};
struct RsE4M3 {
  static constexpr unsigned kExpBits = 4, kMantBits = 3;
  static constexpr unsigned kMaxNorm = 0x7E, kNaNCode = 0x7F;
  static constexpr unsigned kRandBits = 16;
};
struct RsE5M2 {
  static constexpr unsigned kExpBits = 5, kMantBits = 2;
  static constexpr unsigned kMaxNorm = 0x7B, kNaNCode = 0x7F;
  static constexpr unsigned kRandBits = 16;
};
struct RsE2M1 { // no NaN encoding: NaN maps to +MAX_NORM
  static constexpr unsigned kExpBits = 2, kMantBits = 1;
  static constexpr unsigned kMaxNorm = 0x7, kNaNCode = 0x7;
  static constexpr unsigned kRandBits = 8;
};

// Software cvt.rs.satfinite from float32 to the destination format kFmt.
template <typename kFmt>
TL_DEVICE unsigned rs_f32_to_bits(float src, unsigned rbits) {
  static_assert(23 - kFmt::kMantBits >= kFmt::kRandBits,
                "random value wider than the discarded field");
  constexpr int kBias = (1 << (kFmt::kExpBits - 1)) - 1;
  constexpr int kMinNormalExp = 1 - kBias;
  constexpr unsigned kDiscard = 23 - kFmt::kMantBits;
  constexpr unsigned kRandTop = 1u << kFmt::kRandBits;
  const uint32_t ux = reinterpret_cast<const uint32_t &>(src);
  const uint32_t sign = (ux >> 31) << (kFmt::kExpBits + kFmt::kMantBits);
  const uint32_t exp32 = (ux >> 23) & 0xFFu;
  if (exp32 == 0xFFu) {
    if ((ux & 0x7FFFFFu) != 0u)
      return kFmt::kNaNCode;
    return sign | kFmt::kMaxNorm; // |Inf| > MAX_NORM saturates as well
  }
  // A float32 subnormal has no implicit bit; its value is sig * 2^-149.
  const uint32_t sig =
      exp32 == 0u ? (ux & 0x7FFFFFu) : (0x800000u | (ux & 0x7FFFFFu));
  const int unbiased = exp32 == 0u ? -126 : static_cast<int>(exp32) - 127;
  const unsigned rand = rbits & (kRandTop - 1u);
  uint32_t bits;
  if (exp32 != 0u && unbiased >= kMinNormalExp) {
    // Normal range: the low kDiscard bits of the significand are discarded and
    // the random value is added to their top kRandBits bits. A carry propagates
    // through the exponent field by itself.
    const uint32_t discarded = sig & ((1u << kDiscard) - 1u);
    bits = (static_cast<unsigned>(unbiased + kBias) << kFmt::kMantBits) |
           ((sig >> kDiscard) & ((1u << kFmt::kMantBits) - 1u));
    if ((discarded >> (kDiscard - kFmt::kRandBits)) + rand >= kRandTop)
      ++bits;
  } else {
    // Subnormal range of the destination: the unit is
    // 2^(kMinNormalExp - kMantBits) and the discarded field widens to `shift`
    // bits, of which the random value again covers the top kRandBits.
    const int shift = (kMinNormalExp - unbiased) + static_cast<int>(kDiscard);
    const uint32_t rem = shift >= 24 ? sig : (sig & ((1u << shift) - 1u));
    bits = shift >= 24 ? 0u : (sig >> shift);
    if (shift < 24 + static_cast<int>(kFmt::kRandBits) &&
        (rem >> (shift - kFmt::kRandBits)) + rand >= kRandTop)
      ++bits; // may reach the smallest normal encoding
  }
  if (bits > kFmt::kMaxNorm)
    bits = kFmt::kMaxNorm;
  return bits | sign;
}

// Operand packing of cvt.rs.satfinite.{e4m3,e5m2}x4.f32 d, {a, b, e, f}, rbits:
// d[31:24] = a, d[23:16] = b, d[15:8] = e, d[7:0] = f.
template <typename kFmt>
TL_DEVICE uint32_t rs_f32x4_to_fp8x4(float4 src, unsigned rbits) {
  const uint32_t f = rs_f32_to_bits<kFmt>(src.x, rbits);
  const uint32_t e = rs_f32_to_bits<kFmt>(src.y, rbits);
  const uint32_t b = rs_f32_to_bits<kFmt>(src.z, rbits >> 16);
  const uint32_t a = rs_f32_to_bits<kFmt>(src.w, rbits >> 16);
  return f | (e << 8) | (b << 16) | (a << 24);
}

// Operand packing of cvt.rs.satfinite.e2m1x4.f32: d[15:12] = a, d[11:8] = b,
// d[7:4] = e, d[3:0] = f.
TL_DEVICE uint32_t rs_f32x4_to_e2m1x4(float4 src, unsigned rbits) {
  const uint32_t f = rs_f32_to_bits<detail::RsE2M1>(src.x, rbits);
  const uint32_t e = rs_f32_to_bits<detail::RsE2M1>(src.y, rbits >> 16);
  const uint32_t b = rs_f32_to_bits<detail::RsE2M1>(src.z, rbits >> 8);
  const uint32_t a = rs_f32_to_bits<detail::RsE2M1>(src.w, rbits >> 24);
  return f | (e << 4) | (b << 8) | (a << 12);
}

} // namespace detail

// --- float32 -> float16 ------------------------------------------------------

TL_DEVICE unsigned short __tl_cvt_f32x1_to_f16x1_rs_sat(float src,
                                                        unsigned int rbits) {
  return static_cast<unsigned short>(
      detail::rs_f32_to_bits<detail::RsF16>(src, rbits));
}

TL_DEVICE half2 __tl_cvt_f32x2_to_f16x2_rs_sat(float2 src, unsigned int rbits) {
  const uint32_t bits =
      detail::rs_f32_to_bits<detail::RsF16>(src.x, rbits) |
      (detail::rs_f32_to_bits<detail::RsF16>(src.y, rbits >> 16) << 16);
  return *reinterpret_cast<const half2 *>(&bits);
}

// --- float32 -> bfloat16 -----------------------------------------------------

TL_DEVICE unsigned short __tl_cvt_f32x1_to_bf16x1_rs_sat(float src,
                                                         unsigned int rbits) {
  return static_cast<unsigned short>(
      detail::rs_f32_to_bits<detail::RsBf16>(src, rbits));
}

TL_DEVICE __ppu_bfloat162 __tl_cvt_f32x2_to_bf16x2_rs_sat(float2 src,
                                                          unsigned int rbits) {
  return __hg_make_bfloat162(
      __hg_ushort_as_bfloat16(static_cast<unsigned short>(
          detail::rs_f32_to_bits<detail::RsBf16>(src.x, rbits))),
      __hg_ushort_as_bfloat16(static_cast<unsigned short>(
          detail::rs_f32_to_bits<detail::RsBf16>(src.y, rbits >> 16))));
}

// --- float32 -> e4m3 ---------------------------------------------------------

TL_DEVICE __hg_fp8_storage_t
__tl_cvt_f32x1_to_e4m3x1_rs_sat(float src, unsigned int rbits) {
  return static_cast<__hg_fp8_storage_t>(
      detail::rs_f32_to_bits<detail::RsE4M3>(src, rbits));
}

// f = .x and e = .y both read bits [15:0].
TL_DEVICE __hg_fp8x2_storage_t
__tl_cvt_f32x2_to_e4m3x2_rs_sat(float2 src, unsigned int rbits) {
  const uint32_t lo = detail::rs_f32_to_bits<detail::RsE4M3>(src.x, rbits);
  const uint32_t hi = detail::rs_f32_to_bits<detail::RsE4M3>(src.y, rbits);
  return static_cast<__hg_fp8x2_storage_t>(lo | (hi << 8));
}

TL_DEVICE __hg_fp8x4_storage_t
__tl_cvt_f32x4_to_e4m3x4_rs_sat(float4 src, unsigned int rbits) {
  return static_cast<__hg_fp8x4_storage_t>(
      detail::rs_f32x4_to_fp8x4<detail::RsE4M3>(src, rbits));
}

// --- float32 -> e5m2 ---------------------------------------------------------

TL_DEVICE __hg_fp8_storage_t
__tl_cvt_f32x1_to_e5m2x1_rs_sat(float src, unsigned int rbits) {
  return static_cast<__hg_fp8_storage_t>(
      detail::rs_f32_to_bits<detail::RsE5M2>(src, rbits));
}

// f = .x and e = .y both read bits [15:0].
TL_DEVICE __hg_fp8x2_storage_t
__tl_cvt_f32x2_to_e5m2x2_rs_sat(float2 src, unsigned int rbits) {
  const uint32_t lo = detail::rs_f32_to_bits<detail::RsE5M2>(src.x, rbits);
  const uint32_t hi = detail::rs_f32_to_bits<detail::RsE5M2>(src.y, rbits);
  return static_cast<__hg_fp8x2_storage_t>(lo | (hi << 8));
}

TL_DEVICE __hg_fp8x4_storage_t
__tl_cvt_f32x4_to_e5m2x4_rs_sat(float4 src, unsigned int rbits) {
  return static_cast<__hg_fp8x4_storage_t>(
      detail::rs_f32x4_to_fp8x4<detail::RsE5M2>(src, rbits));
}

// --- float32 -> e2m1 ---------------------------------------------------------

TL_DEVICE unsigned char __tl_cvt_f32x1_to_e2m1x1_rs_sat(float src,
                                                        unsigned int rbits) {
  return static_cast<unsigned char>(
      detail::rs_f32_to_bits<detail::RsE2M1>(src, rbits));
}

// f = .x reads bits [7:0] and e = .y reads bits [23:16].
TL_DEVICE unsigned char __tl_cvt_f32x2_to_e2m1x2_rs_sat(float2 src,
                                                        unsigned int rbits) {
  const uint32_t lo = detail::rs_f32_to_bits<detail::RsE2M1>(src.x, rbits);
  const uint32_t hi =
      detail::rs_f32_to_bits<detail::RsE2M1>(src.y, rbits >> 16);
  return static_cast<unsigned char>(lo | (hi << 4));
}

TL_DEVICE unsigned short __tl_cvt_f32x4_to_e2m1x4_rs_sat(float4 src,
                                                         unsigned int rbits) {
  return static_cast<unsigned short>(detail::rs_f32x4_to_e2m1x4(src, rbits));
}

} // namespace tl
