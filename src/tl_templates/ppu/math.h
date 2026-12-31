#pragma once

#include "common.h"

#include <cutlass/fast_math.h>

#define hexp cutlass::fast_exp
#define hlog cutlass::fast_log
#define hsqrt cutlass::fast_sqrt
#define hsin cutlass::fast_sin
#define hcos cutlass::fast_cos
#define htanh cutlass::fast_tanh
#define hpow powf

namespace cutlass {
// Mirror cutlass's own half_t fast_exp (fast_math.h): route through float.
// A direct `return ::hexp(x)` recurses, since `hexp` is #define'd to this
// same cutlass::fast_exp and x is already bfloat16_t.
TL_DEVICE
bfloat16_t fast_exp(bfloat16_t x) { return bfloat16_t(fast_exp(float(x))); }
} // namespace cutlass

namespace tl {
// Use the PPU SDK native reciprocal (__ppu_rcpf -> single v.rcp.f32) instead of
// inline asm ppu.rcp.approx.ftz.f32, which expands to software FTZ emulation
// instructions on PPU hardware without native FTZ rcp support.
TL_DEVICE float fast_rcp(float x) { return __ppu_rcpf(x); }

// Use the PPU SDK native base-2 exponential (__exp2f -> v.exp2.f32).
TL_DEVICE float fast_exp2(float x) { return __exp2f(x); }

// Use the PPU SDK native fast hyperbolic tangent (__ppu_tanhf).
TL_DEVICE float fast_tanh(float x) { return __ppu_tanhf(x); }
} // namespace tl
