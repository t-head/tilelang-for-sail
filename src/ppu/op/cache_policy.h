/*!
 * \file tl/ppu/op/cache_policy.h
 * \brief PPU TIX cache-operator policy contract shared across copy analysis,
 *        copy lowering, LDG/STG lowering, and PPU codegen.
 */

#ifndef TVM_TL_PPU_OP_CACHE_POLICY_H_
#define TVM_TL_PPU_OP_CACHE_POLICY_H_

#include <cstdint>
#include <optional>
#include <string>

#include <tvm/ffi/any.h>
#include <tvm/ffi/string.h>
#include <tvm/tirx/expr.h>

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

inline std::optional<LoadCachePolicy>
TryParseLoadCachePolicy(const std::string &name) {
  if (name == "ca")
    return LoadCachePolicy::kCA;
  if (name == "cr")
    return LoadCachePolicy::kCR;
  if (name == "cg")
    return LoadCachePolicy::kCG;
  if (name == "rt")
    return LoadCachePolicy::kRT;
  if (name == "cs")
    return LoadCachePolicy::kCS;
  if (name == "cv")
    return LoadCachePolicy::kCV;
  if (name == "bl")
    return LoadCachePolicy::kBL;
  if (name == "ba")
    return LoadCachePolicy::kBA;
  return std::nullopt;
}

inline const char *LoadCachePolicyName(LoadCachePolicy policy) {
  switch (policy) {
  case LoadCachePolicy::kCA:
    return "ca";
  case LoadCachePolicy::kCR:
    return "cr";
  case LoadCachePolicy::kCG:
    return "cg";
  case LoadCachePolicy::kRT:
    return "rt";
  case LoadCachePolicy::kCS:
    return "cs";
  case LoadCachePolicy::kCV:
    return "cv";
  case LoadCachePolicy::kBL:
    return "bl";
  case LoadCachePolicy::kBA:
    return "ba";
  case LoadCachePolicy::kNone:
  default:
    return "";
  }
}

inline const char *LoadCachePolicyCppEnum(LoadCachePolicy policy) {
  switch (policy) {
  case LoadCachePolicy::kCA:
    return "tl::LoadCachePolicy::kCA";
  case LoadCachePolicy::kCR:
    return "tl::LoadCachePolicy::kCR";
  case LoadCachePolicy::kCG:
    return "tl::LoadCachePolicy::kCG";
  case LoadCachePolicy::kRT:
    return "tl::LoadCachePolicy::kRT";
  case LoadCachePolicy::kCS:
    return "tl::LoadCachePolicy::kCS";
  case LoadCachePolicy::kCV:
    return "tl::LoadCachePolicy::kCV";
  case LoadCachePolicy::kBL:
    return "tl::LoadCachePolicy::kBL";
  case LoadCachePolicy::kBA:
    return "tl::LoadCachePolicy::kBA";
  case LoadCachePolicy::kNone:
  default:
    return "tl::LoadCachePolicy::kNone";
  }
}

inline std::optional<StoreCachePolicy>
TryParseStoreCachePolicy(const std::string &name) {
  if (name == "wb")
    return StoreCachePolicy::kWB;
  if (name == "cg")
    return StoreCachePolicy::kCG;
  if (name == "wt")
    return StoreCachePolicy::kWT;
  if (name == "cs")
    return StoreCachePolicy::kCS;
  if (name == "bl")
    return StoreCachePolicy::kBL;
  if (name == "ba")
    return StoreCachePolicy::kBA;
  return std::nullopt;
}

inline const char *StoreCachePolicyName(StoreCachePolicy policy) {
  switch (policy) {
  case StoreCachePolicy::kWB:
    return "wb";
  case StoreCachePolicy::kCG:
    return "cg";
  case StoreCachePolicy::kWT:
    return "wt";
  case StoreCachePolicy::kCS:
    return "cs";
  case StoreCachePolicy::kBL:
    return "bl";
  case StoreCachePolicy::kBA:
    return "ba";
  case StoreCachePolicy::kNone:
  default:
    return "";
  }
}

inline const char *StoreCachePolicyCppEnum(StoreCachePolicy policy) {
  switch (policy) {
  case StoreCachePolicy::kWB:
    return "tl::StoreCachePolicy::kWB";
  case StoreCachePolicy::kCG:
    return "tl::StoreCachePolicy::kCG";
  case StoreCachePolicy::kWT:
    return "tl::StoreCachePolicy::kWT";
  case StoreCachePolicy::kCS:
    return "tl::StoreCachePolicy::kCS";
  case StoreCachePolicy::kBL:
    return "tl::StoreCachePolicy::kBL";
  case StoreCachePolicy::kBA:
    return "tl::StoreCachePolicy::kBA";
  case StoreCachePolicy::kNone:
  default:
    return "tl::StoreCachePolicy::kNone";
  }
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
  if (name == "cg")
    return AiuCacheOp::kCG;
  if (name == "rt")
    return AiuCacheOp::kRT;
  if (name == "cs")
    return AiuCacheOp::kCS;
  if (name == "bl")
    return AiuCacheOp::kBL;
  if (name == "ba")
    return AiuCacheOp::kBA;
  return std::nullopt;
}

inline const char *AiuCacheOpCppEnum(AiuCacheOp op) {
  switch (op) {
  case AiuCacheOp::kCG:
    return "tl::AiuCacheOp::kCG";
  case AiuCacheOp::kRT:
    return "tl::AiuCacheOp::kRT";
  case AiuCacheOp::kCS:
    return "tl::AiuCacheOp::kCS";
  case AiuCacheOp::kBL:
    return "tl::AiuCacheOp::kBL";
  case AiuCacheOp::kBA:
    return "tl::AiuCacheOp::kBA";
  case AiuCacheOp::kNone:
  default:
    return "tl::AiuCacheOp::kNone";
  }
}

inline bool IsValidAiuPrefetchBytes(int64_t bytes) {
  return bytes == 0 || bytes == 64 || bytes == 128 || bytes == 256;
}

} // namespace ppu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_OP_CACHE_POLICY_H_
