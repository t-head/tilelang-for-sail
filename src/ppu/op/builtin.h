/*!
 * \file tl/ppu/op/builtin.h
 * \brief PPU-specific builtin intrinsics (cached global loads and stores).
 */

#ifndef TVM_TL_PPU_OP_BUILTIN_H_
#define TVM_TL_PPU_OP_BUILTIN_H_

#include <tvm/ir/op.h>
#include <tvm/tirx/op.h>

namespace tvm {
namespace tl {
namespace ppu {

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
  return dtype.is_scalar() && !dtype.is_bool() && dtype.bits() >= 8 &&
         dtype.bits() % 8 == 0;
}

inline bool IsSupportedPPUCachedAccessBytes(DataType dtype) {
  if (dtype.is_bool() || dtype.is_scalable_vector() || dtype.bits() < 8 ||
      dtype.bits() % 8 != 0) {
    return false;
  }
  int total_bits = dtype.bits() * dtype.lanes();
  if (total_bits % 8 != 0) {
    return false;
  }
  int bytes = total_bits / 8;
  return bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8 || bytes == 16 ||
         bytes == 32;
}

} // namespace ppu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_OP_BUILTIN_H_
