/*!
 * \file tl/ppu/op/cache_policy.h
 * \brief PPU TIX cache-operator policy contract shared across copy analysis,
 *        copy lowering, LDG/STG lowering, and PPU codegen.
 */

#ifndef TVM_TL_PPU_OP_CACHE_POLICY_H_
#define TVM_TL_PPU_OP_CACHE_POLICY_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/op.h>
#include <tvm/tirx/buffer.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>

namespace tvm {
namespace tl {
namespace ppu {

// Copy / AIU call annotation keys.
inline constexpr const char *kLoadCachePolicyAttr = "load_cache_policy";
inline constexpr const char *kStoreCachePolicyAttr = "store_cache_policy";
inline constexpr const char *kAiuPrefetchAttr = "aiu_prefetch";
inline constexpr const char *kAiuCacheOpAttr = "cache_op";
inline constexpr const char *kEvictionPolicyAttr = "eviction_policy";

template <typename T>
inline std::optional<std::string> TryExtractStringAnnotation(const T &val) {
  if (const auto *str = val.template as<tirx::StringImmNode>()) {
    return str->value;
  }
  if (auto s = ffi::Any(val).try_cast<ffi::String>()) {
    return std::string(s.value());
  }
  return std::nullopt;
}

// Scoped TIR AttrStmt keys emitted by PPU copy lowering and consumed by
// LowerLDGSTG and CodeGenTileLangPPU.
inline constexpr const char *kAttrLoadCachePolicy = "tl.ppu_load_cache_policy";
inline constexpr const char *kAttrStoreCachePolicy =
    "tl.ppu_store_cache_policy";

// SAIL TIX §7.1 global load cache operators (.cop).
enum class LoadCachePolicy : uint8_t {
  kNone = 0,
  kCA = 1, // Cache at all levels (L1 + L2 + LLC)
  kCR = 2, // Cache read-only (L2 + LLC, bypass L1; __ldg / kp1)
  kCG = 3, // Cache at global level (LLC only, bypass L1; __ldcg / kp2)
  kRT = 4, // Read-through / bypass all caches (kp3; also valid on AIU)
  kCS = 5, // Cache streaming / evict-first (__ldcs / kp4; also valid on AIU)
  kCV = 6, // Cache volatile / last-use evict-first (__ldcv / kp3)
  kBL = 7, // Bypass L1 + L2 (kp6; also valid on AIU)
  kBA = 8, // Bypass all (kp7; also valid on AIU)
};

// SAIL TIX §7.1 global store cache operators (.cop).
enum class StoreCachePolicy : uint8_t {
  kNone = 0,
  kWB = 1, // Write-back all levels (__stwb / kp0)
  kCG = 2, // Cache at global level / LLC (__stcg / kp2)
  kWT = 3, // Write-through bypass caches (__stwt / kp3)
  kCS = 4, // Cache streaming / evict-first (__stcs / kp4)
  kBL = 5, // Bypass L1 + L2 (kp6)
  kBA = 6, // Bypass all (kp7)
};

// SAIL TIX §7.3 AIU bulk async tensor load cache operators.
enum class AiuCacheOp : uint8_t {
  kNone = 0,
  kCG = 1,
  kRT = 2,
  kCS = 3,
  kBL = 4,
  kBA = 5,
};

namespace detail {

template <typename Enum> struct PolicySpec {
  Enum value;
  const char *name;
  const char *cpp_enum;
};

inline constexpr std::array<PolicySpec<LoadCachePolicy>, 8> kLoadPolicyTable = {
    {{LoadCachePolicy::kCA, "ca", "tl::LoadCachePolicy::kCA"},
     {LoadCachePolicy::kCR, "cr", "tl::LoadCachePolicy::kCR"},
     {LoadCachePolicy::kCG, "cg", "tl::LoadCachePolicy::kCG"},
     {LoadCachePolicy::kRT, "rt", "tl::LoadCachePolicy::kRT"},
     {LoadCachePolicy::kCS, "cs", "tl::LoadCachePolicy::kCS"},
     {LoadCachePolicy::kCV, "cv", "tl::LoadCachePolicy::kCV"},
     {LoadCachePolicy::kBL, "bl", "tl::LoadCachePolicy::kBL"},
     {LoadCachePolicy::kBA, "ba", "tl::LoadCachePolicy::kBA"}}};

inline constexpr std::array<PolicySpec<StoreCachePolicy>, 6> kStorePolicyTable =
    {{{StoreCachePolicy::kWB, "wb", "tl::StoreCachePolicy::kWB"},
      {StoreCachePolicy::kCG, "cg", "tl::StoreCachePolicy::kCG"},
      {StoreCachePolicy::kWT, "wt", "tl::StoreCachePolicy::kWT"},
      {StoreCachePolicy::kCS, "cs", "tl::StoreCachePolicy::kCS"},
      {StoreCachePolicy::kBL, "bl", "tl::StoreCachePolicy::kBL"},
      {StoreCachePolicy::kBA, "ba", "tl::StoreCachePolicy::kBA"}}};

inline constexpr std::array<PolicySpec<AiuCacheOp>, 5> kAiuCacheOpTable = {
    {{AiuCacheOp::kCG, "cg", "tl::AiuCacheOp::kCG"},
     {AiuCacheOp::kRT, "rt", "tl::AiuCacheOp::kRT"},
     {AiuCacheOp::kCS, "cs", "tl::AiuCacheOp::kCS"},
     {AiuCacheOp::kBL, "bl", "tl::AiuCacheOp::kBL"},
     {AiuCacheOp::kBA, "ba", "tl::AiuCacheOp::kBA"}}};

template <typename Enum, size_t N>
inline std::optional<Enum>
ParsePolicyFromTable(const std::array<PolicySpec<Enum>, N> &table,
                     const std::string &name) {
  for (const auto &entry : table) {
    if (name == entry.name) {
      return entry.value;
    }
  }
  return std::nullopt;
}

template <typename Enum, size_t N>
inline const char *
LookupPolicyField(const std::array<PolicySpec<Enum>, N> &table, Enum value,
                  const char *PolicySpec<Enum>::*field, const char *fallback) {
  for (const auto &entry : table) {
    if (entry.value == value) {
      return entry.*field;
    }
  }
  return fallback;
}

} // namespace detail

inline std::optional<LoadCachePolicy>
TryParseLoadCachePolicy(const std::string &name) {
  return detail::ParsePolicyFromTable(detail::kLoadPolicyTable, name);
}

inline const char *LoadCachePolicyName(LoadCachePolicy policy) {
  return detail::LookupPolicyField(detail::kLoadPolicyTable, policy,
                                   &detail::PolicySpec<LoadCachePolicy>::name,
                                   "");
}

inline const char *LoadCachePolicyCppEnum(LoadCachePolicy policy) {
  return detail::LookupPolicyField(
      detail::kLoadPolicyTable, policy,
      &detail::PolicySpec<LoadCachePolicy>::cpp_enum,
      "tl::LoadCachePolicy::kNone");
}

inline std::optional<StoreCachePolicy>
TryParseStoreCachePolicy(const std::string &name) {
  return detail::ParsePolicyFromTable(detail::kStorePolicyTable, name);
}

inline const char *StoreCachePolicyName(StoreCachePolicy policy) {
  return detail::LookupPolicyField(detail::kStorePolicyTable, policy,
                                   &detail::PolicySpec<StoreCachePolicy>::name,
                                   "");
}

inline const char *StoreCachePolicyCppEnum(StoreCachePolicy policy) {
  return detail::LookupPolicyField(
      detail::kStorePolicyTable, policy,
      &detail::PolicySpec<StoreCachePolicy>::cpp_enum,
      "tl::StoreCachePolicy::kNone");
}

inline bool IsAiuSupportedLoadCachePolicy(LoadCachePolicy policy) {
  switch (policy) {
  case LoadCachePolicy::kCG:
  case LoadCachePolicy::kRT:
  case LoadCachePolicy::kCS:
  case LoadCachePolicy::kBL:
  case LoadCachePolicy::kBA:
    return true;
  default:
    return false;
  }
}

inline bool IsCPAsyncSupportedLoadCachePolicy(LoadCachePolicy policy) {
  return policy == LoadCachePolicy::kCA || policy == LoadCachePolicy::kCG;
}

inline std::optional<AiuCacheOp> TryParseAiuCacheOp(const std::string &name) {
  return detail::ParsePolicyFromTable(detail::kAiuCacheOpTable, name);
}

inline const char *AiuCacheOpCppEnum(AiuCacheOp op) {
  return detail::LookupPolicyField(detail::kAiuCacheOpTable, op,
                                   &detail::PolicySpec<AiuCacheOp>::cpp_enum,
                                   "tl::AiuCacheOp::kNone");
}

inline bool IsValidAiuPrefetchBytes(int64_t bytes) {
  return bytes == 0 || bytes == 64 || bytes == 128 || bytes == 256;
}

/*!
 * \brief PPU explicit cache-policy global load intrinsics
 *        (tl.ppu.__ldg, tl.ppu.__ldcv, tl.ppu.__ldcg, tl.ppu.__ldcs,
 *        tl.ppu.__ldca).
 */
TVM_DLL const Op &__ldg();
TVM_DLL const Op &__ldcv();
TVM_DLL const Op &__ldcg();
TVM_DLL const Op &__ldcs();
TVM_DLL const Op &__ldca();

/*!
 * \brief PPU explicit cache-policy global store intrinsics
 *        (tl.ppu.__stwt, tl.ppu.__stcg, tl.ppu.__stcs, tl.ppu.__stwb).
 */
TVM_DLL const Op &__stwt();
TVM_DLL const Op &__stcg();
TVM_DLL const Op &__stcs();
TVM_DLL const Op &__stwb();

inline bool IsPPUCachedLoadOp(const Op &op) {
  return op.same_as(__ldg()) || op.same_as(__ldcv()) || op.same_as(__ldcg()) ||
         op.same_as(__ldcs()) || op.same_as(__ldca());
}

inline bool IsPPUCachedStoreOp(const Op &op) {
  return op.same_as(__stwt()) || op.same_as(__stcg()) || op.same_as(__stcs()) ||
         op.same_as(__stwb());
}

inline bool IsSupportedPPUCachedElemDType(DataType dtype) {
  return dtype.is_scalar() && !dtype.is_bool() &&
         (dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32 ||
          dtype.bits() == 64);
}

inline bool IsSupportedPPUCachedAccessBytes(DataType dtype) {
  if (dtype.is_bool() || dtype.is_scalable_vector()) {
    return false;
  }
  int bits = dtype.bits();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
    return false;
  }
  int lanes = dtype.lanes();
  if (lanes <= 0) {
    return false;
  }
  // Match CodeGenTileLangPPU::PrintType vector lane support: int16/uint16
  // only support up to 8 lanes (16 bytes), while float16/bfloat16 support up
  // to 16 lanes (32 bytes).
  if ((dtype.is_int() || dtype.is_uint()) && bits == 16 && lanes > 8) {
    return false;
  }
  int total_bits = bits * lanes;
  if (total_bits % 8 != 0) {
    return false;
  }
  int bytes = total_bits / 8;
  return bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8 || bytes == 16 ||
         bytes == 32;
}

inline PrimExpr UnwrapLikely(const PrimExpr &cond) {
  PrimExpr cur = cond;
  while (const auto *call = cur.as<tirx::CallNode>()) {
    if (call->op.same_as(tirx::builtin::likely()) && call->args.size() == 1U) {
      cur = call->args[0];
    } else {
      break;
    }
  }
  return cur;
}

inline std::optional<PrimExpr>
TryComputePPUCachedVectorAlignRem(const tirx::Buffer &buffer,
                                  const PrimExpr &lin_off, int64_t access_bytes,
                                  arith::Analyzer *analyzer) {
  int64_t elem_bytes = buffer->dtype.bits() / 8;
  int64_t req_align = std::min<int64_t>(access_bytes, 16);
  if (req_align <= elem_bytes) {
    return IntImm(DataType::Int(64), 0);
  }
  if (buffer->data_alignment <= 0 || buffer->data_alignment % req_align != 0) {
    return std::nullopt;
  }
  PrimExpr byte_off = tvm::cast(DataType::Int(64), lin_off) *
                      IntImm(DataType::Int(64), elem_bytes);
  return analyzer->Simplify(
      tirx::FloorMod(byte_off, IntImm(DataType::Int(64), req_align)));
}

inline bool CanProvePPUCachedVectorAligned(const tirx::Buffer &buffer,
                                           const PrimExpr &base,
                                           int64_t access_bytes,
                                           arith::Analyzer *analyzer) {
  PrimExpr elem_off = buffer->elem_offset.defined()
                          ? buffer->elem_offset
                          : tirx::make_zero(base.dtype());
  PrimExpr lin_off = tvm::cast(DataType::Int(64), base) +
                     tvm::cast(DataType::Int(64), elem_off);
  auto rem = TryComputePPUCachedVectorAlignRem(buffer, lin_off, access_bytes,
                                               analyzer);
  return rem.has_value() && tirx::is_zero(*rem);
}

} // namespace ppu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_OP_CACHE_POLICY_H_
