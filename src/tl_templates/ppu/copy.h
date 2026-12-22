#pragma once

#include "common.h"

namespace tl {

// SAIL TIX §7.1 global load cache operators (.cop).
enum class LoadCachePolicy : uint32_t {
  kNone = 0,
  kCA = 1,
  kCR = 2,
  kCG = 3,
  kRT = 4,
  kCS = 5,
  kCV = 6,
  kBL = 7,
  kBA = 8,
};

// SAIL TIX §7.1 global store cache operators (.cop).
enum class StoreCachePolicy : uint32_t {
  kNone = 0,
  kWB = 1,
  kCG = 2,
  kWT = 3,
  kCS = 4,
  kBL = 5,
  kBA = 6,
};

// SAIL TIX §7.3 AIU bulk async tensor load cache operators.
enum class AiuCacheOp : uint32_t {
  kNone = 0,
  kCG = 1,
  kRT = 2,
  kCS = 3,
  kBL = 4,
  kBA = 5,
};

TL_DEVICE void cp_async_commit() {
  asm volatile("ppu.cp.async.commit_group;\n" ::);
}

template <int N> TL_DEVICE void cp_async_wait() {
  if constexpr (N == 0) {
    asm volatile("ppu.cp.async.wait_all;\n" ::);
  } else {
    asm volatile("ppu.cp.async.wait_group %0;\n" ::"n"(N));
  }
}

template <int N, LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE void cp_async_gs(void const *const smem_addr,
                           void const *global_ptr) {
  static_assert(N == 16 || N == 8 || N == 4);
  static_assert(Policy == LoadCachePolicy::kNone ||
                    Policy == LoadCachePolicy::kCA ||
                    Policy == LoadCachePolicy::kCG,
                "ppu.cp.async only supports default, .ca, or .cg cache policy");
  static_assert(Policy != LoadCachePolicy::kCG || N == 16,
                "ppu.cp.async.cg requires 16-byte transfers");
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  // Default to .ca across all transfer sizes so PPU TIX consistently lowers
  // async copies to kp1 (L2+LLC) instead of kp2 (.cg), while preserving
  // explicit load_cache_policy="cg" selection for 16-byte transfers.
  constexpr bool kUseCG = (Policy == LoadCachePolicy::kCG);
  if constexpr (kUseCG) {
    asm volatile(
#if TL_ENABLE_L2_PREFETCH
        "ppu.cp.async.cg.shared.global.L2::128B [%0], [%1], %2;"
#else
        "ppu.cp.async.cg.shared.global [%0], [%1], %2;"
#endif
        ::"r"(addr),
        "l"((void const *)(global_ptr)), "n"(N));
  } else {
    asm volatile(
#if TL_ENABLE_L2_PREFETCH
        "ppu.cp.async.ca.shared.global.L2::128B [%0], [%1], %2;"
#else
        "ppu.cp.async.ca.shared.global [%0], [%1], %2;"
#endif
        ::"r"(addr),
        "l"((void const *)(global_ptr)), "n"(N));
  }
}

template <int N, LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE void cp_async_gs_conditional(void const *const smem_addr,
                                       void const *global_ptr, bool cond) {
  static_assert(N == 16 || N == 8 || N == 4);
  static_assert(Policy == LoadCachePolicy::kNone ||
                    Policy == LoadCachePolicy::kCA ||
                    Policy == LoadCachePolicy::kCG,
                "ppu.cp.async only supports default, .ca, or .cg cache policy");
  static_assert(Policy != LoadCachePolicy::kCG || N == 16,
                "ppu.cp.async.cg requires 16-byte transfers");
  int bytes = cond ? N : 0;
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  constexpr bool kUseCG = (Policy == LoadCachePolicy::kCG);
  if constexpr (kUseCG) {
    asm volatile(
#if TL_ENABLE_L2_PREFETCH
        "ppu.cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;"
#else
        "ppu.cp.async.cg.shared.global [%0], [%1], %2, %3;"
#endif
        ::"r"(addr),
        "l"((void const *)(global_ptr)), "n"(N), "r"(bytes));
  } else {
    asm volatile(
#if TL_ENABLE_L2_PREFETCH
        "ppu.cp.async.ca.shared.global.L2::128B [%0], [%1], %2, %3;"
#else
        "ppu.cp.async.ca.shared.global [%0], [%1], %2, %3;"
#endif
        ::"r"(addr),
        "l"((void const *)(global_ptr)), "n"(N), "r"(bytes));
  }
}

namespace detail {

#define TL_PPU_TIX_LD_U8(COP)                                                  \
  do {                                                                         \
    uint32_t tmp;                                                              \
    asm volatile("ppu.ld.global." COP ".u8 %0, [%1];"                          \
                 : "=r"(tmp)                                                   \
                 : "l"(ptr)                                                    \
                 : "memory");                                                  \
    return static_cast<unsigned char>(tmp);                                    \
  } while (0)

#define TL_PPU_TIX_LD_U16(COP)                                                 \
  do {                                                                         \
    unsigned short tmp;                                                        \
    asm volatile("ppu.ld.global." COP ".u16 %0, [%1];"                         \
                 : "=h"(tmp)                                                   \
                 : "l"(ptr)                                                    \
                 : "memory");                                                  \
    return tmp;                                                                \
  } while (0)

#define TL_PPU_TIX_LD_U32(COP)                                                 \
  do {                                                                         \
    unsigned int tmp;                                                          \
    asm volatile("ppu.ld.global." COP ".u32 %0, [%1];"                         \
                 : "=r"(tmp)                                                   \
                 : "l"(ptr)                                                    \
                 : "memory");                                                  \
    return tmp;                                                                \
  } while (0)

#define TL_PPU_TIX_LD_U64(COP)                                                 \
  do {                                                                         \
    uint2 tmp;                                                                 \
    asm volatile("ppu.ld.global." COP ".v2.u32 {%0, %1}, [%2];"                \
                 : "=r"(tmp.x), "=r"(tmp.y)                                    \
                 : "l"(ptr)                                                    \
                 : "memory");                                                  \
    return tmp;                                                                \
  } while (0)

#define TL_PPU_TIX_LD_U128(COP)                                                \
  do {                                                                         \
    uint4 tmp;                                                                 \
    asm volatile("ppu.ld.global." COP ".v4.u32 {%0, %1, %2, %3}, [%4];"        \
                 : "=r"(tmp.x), "=r"(tmp.y), "=r"(tmp.z), "=r"(tmp.w)          \
                 : "l"(ptr)                                                    \
                 : "memory");                                                  \
    return tmp;                                                                \
  } while (0)

#define TL_PPU_DISPATCH_TIX_LD(MACRO)                                          \
  if constexpr (Policy == LoadCachePolicy::kRT) {                              \
    MACRO("rt");                                                               \
  } else if constexpr (Policy == LoadCachePolicy::kBL) {                       \
    MACRO("bl");                                                               \
  } else {                                                                     \
    MACRO("ba");                                                               \
  }

template <LoadCachePolicy Policy, typename Carrier>
TL_DEVICE Carrier load_carrier_cached(const void *ptr) {
  if constexpr (Policy == LoadCachePolicy::kNone) {
    return *reinterpret_cast<const Carrier *>(ptr);
  } else if constexpr (Policy == LoadCachePolicy::kCA) {
    return __ldca(reinterpret_cast<const Carrier *>(ptr));
  } else if constexpr (Policy == LoadCachePolicy::kCR) {
    return __ldg(reinterpret_cast<const Carrier *>(ptr));
  } else if constexpr (Policy == LoadCachePolicy::kCG) {
    return __ldcg(reinterpret_cast<const Carrier *>(ptr));
  } else if constexpr (Policy == LoadCachePolicy::kCS) {
    return __ldcs(reinterpret_cast<const Carrier *>(ptr));
  } else if constexpr (Policy == LoadCachePolicy::kCV) {
    return __ldcv(reinterpret_cast<const Carrier *>(ptr));
  } else if constexpr (sizeof(Carrier) == 1) {
    TL_PPU_DISPATCH_TIX_LD(TL_PPU_TIX_LD_U8)
  } else if constexpr (sizeof(Carrier) == 2) {
    TL_PPU_DISPATCH_TIX_LD(TL_PPU_TIX_LD_U16)
  } else if constexpr (sizeof(Carrier) == 4) {
    TL_PPU_DISPATCH_TIX_LD(TL_PPU_TIX_LD_U32)
  } else if constexpr (sizeof(Carrier) == 8) {
    TL_PPU_DISPATCH_TIX_LD(TL_PPU_TIX_LD_U64)
  } else {
    static_assert(sizeof(Carrier) == 16, "Unsupported load carrier size");
    TL_PPU_DISPATCH_TIX_LD(TL_PPU_TIX_LD_U128)
  }
}

#undef TL_PPU_DISPATCH_TIX_LD
#undef TL_PPU_TIX_LD_U8
#undef TL_PPU_TIX_LD_U16
#undef TL_PPU_TIX_LD_U32
#undef TL_PPU_TIX_LD_U64
#undef TL_PPU_TIX_LD_U128

#define TL_PPU_TIX_ST_U8(COP)                                                  \
  do {                                                                         \
    uint32_t tmp = static_cast<uint32_t>(val);                                 \
    asm volatile("ppu.st.global." COP ".u8 [%0], %1;"                          \
                 :                                                             \
                 : "l"(ptr), "r"(tmp)                                          \
                 : "memory");                                                  \
  } while (0)

#define TL_PPU_TIX_ST_U16(COP)                                                 \
  asm volatile("ppu.st.global." COP ".u16 [%0], %1;"                           \
               :                                                               \
               : "l"(ptr), "h"(val)                                            \
               : "memory")

#define TL_PPU_TIX_ST_U32(COP)                                                 \
  asm volatile("ppu.st.global." COP ".u32 [%0], %1;"                           \
               :                                                               \
               : "l"(ptr), "r"(val)                                            \
               : "memory")

#define TL_PPU_TIX_ST_U64(COP)                                                 \
  asm volatile("ppu.st.global." COP ".v2.u32 [%0], {%1, %2};"                  \
               :                                                               \
               : "l"(ptr), "r"(val.x), "r"(val.y)                              \
               : "memory")

#define TL_PPU_TIX_ST_U128(COP)                                                \
  asm volatile("ppu.st.global." COP ".v4.u32 [%0], {%1, %2, %3, %4};"          \
               :                                                               \
               : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)      \
               : "memory")

#define TL_PPU_DISPATCH_TIX_ST(MACRO)                                          \
  if constexpr (Policy == StoreCachePolicy::kBL) {                             \
    MACRO("bl");                                                               \
  } else {                                                                     \
    MACRO("ba");                                                               \
  }

template <StoreCachePolicy Policy, typename Carrier>
TL_DEVICE void store_carrier_cached(void *ptr, Carrier val) {
  if constexpr (Policy == StoreCachePolicy::kNone) {
    *reinterpret_cast<Carrier *>(ptr) = val;
  } else if constexpr (Policy == StoreCachePolicy::kWB) {
    __stwb(reinterpret_cast<Carrier *>(ptr), val);
  } else if constexpr (Policy == StoreCachePolicy::kCG) {
    __stcg(reinterpret_cast<Carrier *>(ptr), val);
  } else if constexpr (Policy == StoreCachePolicy::kCS) {
    __stcs(reinterpret_cast<Carrier *>(ptr), val);
  } else if constexpr (Policy == StoreCachePolicy::kWT) {
    __stwt(reinterpret_cast<Carrier *>(ptr), val);
  } else if constexpr (sizeof(Carrier) == 1) {
    TL_PPU_DISPATCH_TIX_ST(TL_PPU_TIX_ST_U8)
  } else if constexpr (sizeof(Carrier) == 2) {
    TL_PPU_DISPATCH_TIX_ST(TL_PPU_TIX_ST_U16)
  } else if constexpr (sizeof(Carrier) == 4) {
    TL_PPU_DISPATCH_TIX_ST(TL_PPU_TIX_ST_U32)
  } else if constexpr (sizeof(Carrier) == 8) {
    TL_PPU_DISPATCH_TIX_ST(TL_PPU_TIX_ST_U64)
  } else {
    static_assert(sizeof(Carrier) == 16, "Unsupported store carrier size");
    TL_PPU_DISPATCH_TIX_ST(TL_PPU_TIX_ST_U128)
  }
}

#undef TL_PPU_DISPATCH_TIX_ST
#undef TL_PPU_TIX_ST_U8
#undef TL_PPU_TIX_ST_U16
#undef TL_PPU_TIX_ST_U32
#undef TL_PPU_TIX_ST_U64
#undef TL_PPU_TIX_ST_U128

} // namespace detail

template <LoadCachePolicy Policy, typename T>
TL_DEVICE T load_global_cached(const T *ptr) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                    sizeof(T) == 8 || sizeof(T) == 16 || sizeof(T) == 32,
                "tl::load_global_cached supports 1/2/4/8/16/32-byte types");
  T ret;
  if constexpr (sizeof(T) == 1) {
    auto v = detail::load_carrier_cached<Policy, unsigned char>(ptr);
    __builtin_memcpy(&ret, &v, 1);
  } else if constexpr (sizeof(T) == 2) {
    auto v = detail::load_carrier_cached<Policy, unsigned short>(ptr);
    __builtin_memcpy(&ret, &v, 2);
  } else if constexpr (sizeof(T) == 4) {
    auto v = detail::load_carrier_cached<Policy, unsigned int>(ptr);
    __builtin_memcpy(&ret, &v, 4);
  } else if constexpr (sizeof(T) == 8) {
    auto v = detail::load_carrier_cached<Policy, uint2>(ptr);
    __builtin_memcpy(&ret, &v, 8);
  } else if constexpr (sizeof(T) == 16) {
    auto v = detail::load_carrier_cached<Policy, uint4>(ptr);
    __builtin_memcpy(&ret, &v, 16);
  } else {
    uint4 halves[2];
    halves[0] = detail::load_carrier_cached<Policy, uint4>(ptr);
    halves[1] = detail::load_carrier_cached<Policy, uint4>(
        reinterpret_cast<const uint8_t *>(ptr) + 16);
    __builtin_memcpy(&ret, halves, 32);
  }
  return ret;
}

template <StoreCachePolicy Policy, typename T>
TL_DEVICE void store_global_cached(void *ptr, const T &value) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                    sizeof(T) == 8 || sizeof(T) == 16 || sizeof(T) == 32,
                "tl::store_global_cached supports 1/2/4/8/16/32-byte types");
  if constexpr (sizeof(T) == 1) {
    unsigned char v;
    __builtin_memcpy(&v, &value, 1);
    detail::store_carrier_cached<Policy, unsigned char>(ptr, v);
  } else if constexpr (sizeof(T) == 2) {
    unsigned short v;
    __builtin_memcpy(&v, &value, 2);
    detail::store_carrier_cached<Policy, unsigned short>(ptr, v);
  } else if constexpr (sizeof(T) == 4) {
    unsigned int v;
    __builtin_memcpy(&v, &value, 4);
    detail::store_carrier_cached<Policy, unsigned int>(ptr, v);
  } else if constexpr (sizeof(T) == 8) {
    uint2 v;
    __builtin_memcpy(&v, &value, 8);
    detail::store_carrier_cached<Policy, uint2>(ptr, v);
  } else if constexpr (sizeof(T) == 16) {
    uint4 v;
    __builtin_memcpy(&v, &value, 16);
    detail::store_carrier_cached<Policy, uint4>(ptr, v);
  } else {
    uint4 halves[2];
    __builtin_memcpy(halves, &value, 32);
    detail::store_carrier_cached<Policy, uint4>(ptr, halves[0]);
    detail::store_carrier_cached<Policy, uint4>(
        reinterpret_cast<uint8_t *>(ptr) + 16, halves[1]);
  }
}

// Global memory load intrinsics with explicit vector widths
// Following CUTLASS style with template specialization

// Primary template declaration
template <typename AccessType, int LoadBytes,
          LoadCachePolicy Policy = LoadCachePolicy::kNone>
struct global_load;

#define TL_PPU_PRED_LD_32(MOD)                                                 \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %2, 0;\n"                                 \
               "  @p ppu.ld.global" MOD ".u32 %0, [%1];\n"                     \
               "}\n"                                                           \
               : "+r"(data)                                                    \
               : "l"(ptr), "r"((int)pred_guard)                                \
               : "memory")

#define TL_PPU_PRED_LD_64(MOD)                                                 \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %3, 0;\n"                                 \
               "  @p ppu.ld.global" MOD ".v2.u32 {%0, %1}, [%2];\n"            \
               "}\n"                                                           \
               : "+r"(data.x), "+r"(data.y)                                    \
               : "l"(ptr), "r"((int)pred_guard)                                \
               : "memory")

#define TL_PPU_PRED_LD_128(MOD)                                                \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %5, 0;\n"                                 \
               "  @p ppu.ld.global" MOD ".v4.u32 {%0, %1, %2, %3}, [%4];\n"    \
               "}\n"                                                           \
               : "+r"(data.x), "+r"(data.y), "+r"(data.z), "+r"(data.w)        \
               : "l"(ptr), "r"((int)pred_guard)                                \
               : "memory")

#if TL_ENABLE_L2_PREFETCH
#define TL_PPU_PRED_LD_NONE_MOD ".L2::128B"
#else
#define TL_PPU_PRED_LD_NONE_MOD ""
#endif

#define TL_PPU_DISPATCH_PRED_LD(MACRO)                                         \
  if constexpr (Policy == LoadCachePolicy::kNone) {                            \
    MACRO(TL_PPU_PRED_LD_NONE_MOD);                                            \
  } else if constexpr (Policy == LoadCachePolicy::kCA) {                       \
    MACRO(".ca");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kCR) {                       \
    MACRO(".cr");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kCG) {                       \
    MACRO(".cg");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kRT) {                       \
    MACRO(".rt");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kCS) {                       \
    MACRO(".cs");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kCV) {                       \
    MACRO(".cv");                                                              \
  } else if constexpr (Policy == LoadCachePolicy::kBL) {                       \
    MACRO(".bl");                                                              \
  } else {                                                                     \
    MACRO(".ba");                                                              \
  }

// ldg32: Load 32 bits (4 bytes) from global memory
template <typename AccessType, LoadCachePolicy Policy>
struct global_load<AccessType, 4, Policy> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    unsigned &data = reinterpret_cast<unsigned &>(D);
    TL_PPU_DISPATCH_PRED_LD(TL_PPU_PRED_LD_32)
  }
};

// ldg64: Load 64 bits (8 bytes) from global memory
template <typename AccessType, LoadCachePolicy Policy>
struct global_load<AccessType, 8, Policy> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    uint2 &data = reinterpret_cast<uint2 &>(D);
    TL_PPU_DISPATCH_PRED_LD(TL_PPU_PRED_LD_64)
  }
};

// ldg128: Load 128 bits (16 bytes) from global memory
template <typename AccessType, LoadCachePolicy Policy>
struct global_load<AccessType, 16, Policy> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    uint4 &data = reinterpret_cast<uint4 &>(D);
    TL_PPU_DISPATCH_PRED_LD(TL_PPU_PRED_LD_128)
  }
};

#undef TL_PPU_PRED_LD_NONE_MOD
#undef TL_PPU_DISPATCH_PRED_LD
#undef TL_PPU_PRED_LD_32
#undef TL_PPU_PRED_LD_64
#undef TL_PPU_PRED_LD_128

// Convenience wrapper functions for direct use
// load_global_32: Load 32 bits, return uint32_t
template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint32_t load_global_32(const void *ptr) {
  if constexpr (Policy != LoadCachePolicy::kNone) {
    return detail::load_carrier_cached<Policy, unsigned int>(ptr);
  } else {
    uint32_t ret{};
    global_load<uint32_t, 4, Policy>(ret, ptr, true);
    return ret;
  }
}

// load_global_64: Load 64 bits, return uint2
template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint2 load_global_64(const void *ptr) {
  if constexpr (Policy != LoadCachePolicy::kNone) {
    return detail::load_carrier_cached<Policy, uint2>(ptr);
  } else {
    uint2 ret{};
    global_load<uint2, 8, Policy>(ret, ptr, true);
    return ret;
  }
}

// load_global_128: Load 128 bits, return uint4
template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint4 load_global_128(const void *ptr) {
  if constexpr (Policy != LoadCachePolicy::kNone) {
    return detail::load_carrier_cached<Policy, uint4>(ptr);
  } else {
    uint4 ret{};
    global_load<uint4, 16, Policy>(ret, ptr, true);
    return ret;
  }
}

// Predicated (conditional) versions
template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint32_t load_global_32_conditional(const void *ptr, bool pred) {
  uint32_t ret{};
  global_load<uint32_t, 4, Policy>(ret, ptr, pred);
  return ret;
}

template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint2 load_global_64_conditional(const void *ptr, bool pred) {
  uint2 ret{};
  global_load<uint2, 8, Policy>(ret, ptr, pred);
  return ret;
}

template <LoadCachePolicy Policy = LoadCachePolicy::kNone>
TL_DEVICE uint4 load_global_128_conditional(const void *ptr, bool pred) {
  uint4 ret{};
  global_load<uint4, 16, Policy>(ret, ptr, pred);
  return ret;
}

// Shared memory load/store intrinsics with explicit vector widths

TL_DEVICE uint32_t load_shared_32(const void *ptr) {
  return *reinterpret_cast<const uint32_t *>(ptr);
}

TL_DEVICE uint2 load_shared_64(const void *ptr) {
  return *reinterpret_cast<const uint2 *>(ptr);
}

TL_DEVICE uint4 load_shared_128(const void *ptr) {
  return *reinterpret_cast<const uint4 *>(ptr);
}

TL_DEVICE void store_shared_32(void *ptr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(ptr) = value;
}

TL_DEVICE void store_shared_64(void *ptr, uint2 value) {
  *reinterpret_cast<uint2 *>(ptr) = value;
}

TL_DEVICE void store_shared_128(void *ptr, uint4 value) {
  *reinterpret_cast<uint4 *>(ptr) = value;
}

// Global memory store intrinsics with explicit vector widths
// Following CUTLASS style with template specialization

// Primary template declaration
template <typename AccessType, int StoreBytes,
          StoreCachePolicy Policy = StoreCachePolicy::kNone>
struct global_store;

#define TL_PPU_PRED_ST_32(MOD)                                                 \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %2, 0;\n"                                 \
               "  @p ppu.st.global" MOD ".u32 [%0], %1;\n"                     \
               "}\n"                                                           \
               :                                                               \
               : "l"(ptr), "r"(data), "r"((int)pred_guard)                     \
               : "memory")

#define TL_PPU_PRED_ST_64(MOD)                                                 \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %3, 0;\n"                                 \
               "  @p ppu.st.global" MOD ".v2.u32 [%0], {%1, %2};\n"            \
               "}\n"                                                           \
               :                                                               \
               : "l"(ptr), "r"(data.x), "r"(data.y), "r"((int)pred_guard)      \
               : "memory")

#define TL_PPU_PRED_ST_128(MOD)                                                \
  asm volatile("{\n"                                                           \
               "  .reg .pred p;\n"                                             \
               "  ppu.cmpp.ne.b32 p, %5, 0;\n"                                 \
               "  @p ppu.st.global" MOD ".v4.u32 [%0], {%1, %2, %3, %4};\n"    \
               "}\n"                                                           \
               :                                                               \
               : "l"(ptr), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w), \
                 "r"((int)pred_guard)                                          \
               : "memory")

#define TL_PPU_DISPATCH_PRED_ST(MACRO)                                         \
  if constexpr (Policy == StoreCachePolicy::kNone) {                           \
    MACRO("");                                                                 \
  } else if constexpr (Policy == StoreCachePolicy::kWB) {                      \
    MACRO(".wb");                                                              \
  } else if constexpr (Policy == StoreCachePolicy::kCG) {                      \
    MACRO(".cg");                                                              \
  } else if constexpr (Policy == StoreCachePolicy::kWT) {                      \
    MACRO(".wt");                                                              \
  } else if constexpr (Policy == StoreCachePolicy::kCS) {                      \
    MACRO(".cs");                                                              \
  } else if constexpr (Policy == StoreCachePolicy::kBL) {                      \
    MACRO(".bl");                                                              \
  } else {                                                                     \
    MACRO(".ba");                                                              \
  }

// stg32: Store 32 bits (4 bytes) to global memory
template <typename AccessType, StoreCachePolicy Policy>
struct global_store<AccessType, 4, Policy> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    unsigned const &data = reinterpret_cast<unsigned const &>(D);
    TL_PPU_DISPATCH_PRED_ST(TL_PPU_PRED_ST_32)
  }
};

// stg64: Store 64 bits (8 bytes) to global memory
template <typename AccessType, StoreCachePolicy Policy>
struct global_store<AccessType, 8, Policy> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    uint2 const &data = reinterpret_cast<uint2 const &>(D);
    TL_PPU_DISPATCH_PRED_ST(TL_PPU_PRED_ST_64)
  }
};

// stg128: Store 128 bits (16 bytes) to global memory
template <typename AccessType, StoreCachePolicy Policy>
struct global_store<AccessType, 16, Policy> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    uint4 const &data = reinterpret_cast<uint4 const &>(D);
    TL_PPU_DISPATCH_PRED_ST(TL_PPU_PRED_ST_128)
  }
};

#undef TL_PPU_DISPATCH_PRED_ST
#undef TL_PPU_PRED_ST_32
#undef TL_PPU_PRED_ST_64
#undef TL_PPU_PRED_ST_128

// Convenience wrapper functions for direct use
// store_global_32: Store 32 bits
template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_32(void *ptr, uint32_t value) {
  if constexpr (Policy != StoreCachePolicy::kNone) {
    detail::store_carrier_cached<Policy, unsigned int>(ptr, value);
  } else {
    global_store<uint32_t, 4, Policy>(ptr, value, true);
  }
}

// store_global_64: Store 64 bits
template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_64(void *ptr, uint2 value) {
  if constexpr (Policy != StoreCachePolicy::kNone) {
    detail::store_carrier_cached<Policy, uint2>(ptr, value);
  } else {
    global_store<uint2, 8, Policy>(ptr, value, true);
  }
}

// store_global_128: Store 128 bits
template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_128(void *ptr, uint4 value) {
  if constexpr (Policy != StoreCachePolicy::kNone) {
    detail::store_carrier_cached<Policy, uint4>(ptr, value);
  } else {
    global_store<uint4, 16, Policy>(ptr, value, true);
  }
}

// Predicated (conditional) versions
template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_32_conditional(void *ptr, uint32_t value,
                                           bool pred) {
  global_store<uint32_t, 4, Policy>(ptr, value, pred);
}

template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_64_conditional(void *ptr, uint2 value, bool pred) {
  global_store<uint2, 8, Policy>(ptr, value, pred);
}

template <StoreCachePolicy Policy = StoreCachePolicy::kNone>
TL_DEVICE void store_global_128_conditional(void *ptr, uint4 value, bool pred) {
  global_store<uint4, 16, Policy>(ptr, value, pred);
}

// 256-bit global accessors performed as two 128-bit halves.
template <LoadCachePolicy Policy = LoadCachePolicy::kNone, typename T>
TL_DEVICE T load_global_256_conditional(const T *ptr, bool pred) {
  static_assert(
      sizeof(T) == 32,
      "tl::load_global_256_conditional requires a 32-byte vector type");
  uint4 halves[2] = {};
  global_load<uint4, 16, Policy>(halves[0], ptr, pred);
  global_load<uint4, 16, Policy>(
      halves[1], reinterpret_cast<const uint8_t *>(ptr) + 16, pred);
  T ret;
  __builtin_memcpy(&ret, halves, 32);
  return ret;
}

template <LoadCachePolicy Policy = LoadCachePolicy::kNone, typename T>
TL_DEVICE T load_global_256(const T *ptr) {
  static_assert(sizeof(T) == 32,
                "tl::load_global_256 requires a 32-byte vector type");
  if constexpr (Policy != LoadCachePolicy::kNone) {
    return load_global_cached<Policy, T>(ptr);
  } else {
    return load_global_256_conditional<Policy, T>(ptr, true);
  }
}

template <StoreCachePolicy Policy = StoreCachePolicy::kNone, typename T>
TL_DEVICE void store_global_256_conditional(void *ptr, const T &value,
                                            bool pred) {
  static_assert(
      sizeof(T) == 32,
      "tl::store_global_256_conditional requires a 32-byte vector type");
  uint4 halves[2];
  __builtin_memcpy(halves, &value, 32);
  global_store<uint4, 16, Policy>(ptr, halves[0], pred);
  global_store<uint4, 16, Policy>(reinterpret_cast<uint8_t *>(ptr) + 16,
                                  halves[1], pred);
}

template <StoreCachePolicy Policy = StoreCachePolicy::kNone, typename T>
TL_DEVICE void store_global_256(void *ptr, const T &value) {
  static_assert(sizeof(T) == 32,
                "tl::store_global_256 requires a 32-byte vector type");
  if constexpr (Policy != StoreCachePolicy::kNone) {
    store_global_cached<Policy, T>(ptr, value);
  } else {
    store_global_256_conditional<Policy, T>(ptr, value, true);
  }
}

template <LoadCachePolicy Policy, typename VecT, typename ElemT>
TL_DEVICE VecT load_global_cached_tail(const ElemT *buf_base,
                                       int64_t flat_offset, int64_t base_idx,
                                       int64_t dim_extent, ElemT safe_val) {
  static_assert(sizeof(VecT) % sizeof(ElemT) == 0,
                "tl::load_global_cached_tail vector size must be a multiple of "
                "element size");
  constexpr int kLanes = static_cast<int>(sizeof(VecT) / sizeof(ElemT));
  ElemT tmp[kLanes];
#pragma unroll
  for (int lane = 0; lane < kLanes; ++lane) {
    int64_t idx = base_idx + lane;
    tmp[lane] =
        (idx >= 0 && idx < dim_extent)
            ? load_global_cached<Policy>(buf_base + (flat_offset + lane))
            : safe_val;
  }
  VecT ret;
  __builtin_memcpy(&ret, tmp, sizeof(VecT));
  return ret;
}

template <StoreCachePolicy Policy, typename VecT, typename ElemT>
TL_DEVICE void store_global_cached_tail(void *buf_base, VecT val,
                                        int64_t flat_offset, int64_t base_idx,
                                        int64_t dim_extent) {
  static_assert(
      sizeof(VecT) % sizeof(ElemT) == 0,
      "tl::store_global_cached_tail vector size must be a multiple of "
      "element size");
  constexpr int kLanes = static_cast<int>(sizeof(VecT) / sizeof(ElemT));
  ElemT tmp[kLanes];
  __builtin_memcpy(tmp, &val, sizeof(VecT));
  ElemT *elem_ptr = reinterpret_cast<ElemT *>(buf_base);
#pragma unroll
  for (int lane = 0; lane < kLanes; ++lane) {
    int64_t idx = base_idx + lane;
    if (idx >= 0 && idx < dim_extent) {
      store_global_cached<Policy>(elem_ptr + (flat_offset + lane), tmp[lane]);
    }
  }
}

enum class AiuPrefetch : uint32_t {
  kNone = 0,
  kLLC64B = 64,
  kLLC128B = 128,
  kLLC256B = 256,
};

template <bool Swizzled = true, AiuCacheOp CacheOp = AiuCacheOp::kNone>
TL_DEVICE void aiu_load(void const *smem_ptr, void const *global_ptr,
                        uint32_t dim_c, uint32_t dim_w, uint32_t cube_c,
                        uint32_t cube_w, uint64_t stride_w_bytes,
                        int32_t start_c, int32_t start_w, uint32_t swzl_mode,
                        AiuPrefetch prefetch = Swizzled ? AiuPrefetch::kLLC128B
                                                        : AiuPrefetch::kNone) {
  uint32_t smem_addr = smem_ptr_to_uint(smem_ptr);
  uint64_t stride_n_bytes = stride_w_bytes * dim_w;
#define TL_AIU_LOAD_ASM(CACHE_OP, PREFETCH, LAYOUT)                            \
  asm volatile(                                                                \
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile" CACHE_OP PREFETCH   \
      ".padz." LAYOUT ".b8 [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, "           \
      "{%8, %9}, {%10, %11, %12}, %13;\n"                                      \
      :                                                                        \
      : "r"(smem_addr), "l"(global_ptr), "r"(dim_c), "r"(dim_w), "r"(1),       \
        "r"(cube_c), "r"(cube_w), "r"(1), "l"(stride_w_bytes),                 \
        "l"(stride_n_bytes), "r"(start_c), "r"(start_w), "r"(0),               \
        "r"(swzl_mode))

#define TL_AIU_LOAD_DISPATCH_PREFETCH(CACHE_OP)                                \
  switch (prefetch) {                                                          \
  case AiuPrefetch::kNone:                                                     \
    if constexpr (Swizzled) {                                                  \
      TL_AIU_LOAD_ASM(CACHE_OP, "", "swzl");                                   \
    } else {                                                                   \
      TL_AIU_LOAD_ASM(CACHE_OP, "", "linear");                                 \
    }                                                                          \
    break;                                                                     \
  case AiuPrefetch::kLLC64B:                                                   \
    if constexpr (Swizzled) {                                                  \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::64B", "swzl");                          \
    } else {                                                                   \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::64B", "linear");                        \
    }                                                                          \
    break;                                                                     \
  case AiuPrefetch::kLLC128B:                                                  \
    if constexpr (Swizzled) {                                                  \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::128B", "swzl");                         \
    } else {                                                                   \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::128B", "linear");                       \
    }                                                                          \
    break;                                                                     \
  case AiuPrefetch::kLLC256B:                                                  \
    if constexpr (Swizzled) {                                                  \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::256B", "swzl");                         \
    } else {                                                                   \
      TL_AIU_LOAD_ASM(CACHE_OP, ".LLC::256B", "linear");                       \
    }                                                                          \
    break;                                                                     \
  default:                                                                     \
    TILELANG_UNREACHABLE("Invalid AIU prefetch mode");                         \
  }

  if constexpr (CacheOp == AiuCacheOp::kNone) {
    TL_AIU_LOAD_DISPATCH_PREFETCH("");
  } else if constexpr (CacheOp == AiuCacheOp::kCG) {
    TL_AIU_LOAD_DISPATCH_PREFETCH(".cg");
  } else if constexpr (CacheOp == AiuCacheOp::kRT) {
    TL_AIU_LOAD_DISPATCH_PREFETCH(".rt");
  } else if constexpr (CacheOp == AiuCacheOp::kCS) {
    TL_AIU_LOAD_DISPATCH_PREFETCH(".cs");
  } else if constexpr (CacheOp == AiuCacheOp::kBL) {
    TL_AIU_LOAD_DISPATCH_PREFETCH(".bl");
  } else if constexpr (CacheOp == AiuCacheOp::kBA) {
    TL_AIU_LOAD_DISPATCH_PREFETCH(".ba");
  } else {
    TILELANG_UNREACHABLE("Invalid AIU cache operator");
  }
#undef TL_AIU_LOAD_DISPATCH_PREFETCH
#undef TL_AIU_LOAD_ASM
}

} // namespace tl
