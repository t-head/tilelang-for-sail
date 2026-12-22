/*!
 * \file tl/ppu/op/builtin.cc
 * \brief PPU-specific builtin intrinsic registrations.
 */

#include "ppu/op/builtin.h"

#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
namespace ppu {

using namespace tirx;

#define TIR_DEFINE_PPU_BUILTIN(OpName)                                         \
  const Op &OpName() {                                                         \
    static const Op &op = Op::Get("tl.ppu." #OpName);                          \
    return op;                                                                 \
  }                                                                            \
  TVM_REGISTER_OP("tl.ppu." #OpName)                                           \
      .set_attr<TScriptPrinterName>("TScriptPrinterName", "ppu." #OpName)

// Explicit PPU cached global loads: registered as kReadState so Simplify does
// not hoist or inline them across intervening stores, and TVectorizable so the
// shared loop vectorizer widens contiguous loads inside PPU pipelines without
// adding PPU-specific branches to common passes.
TIR_DEFINE_PPU_BUILTIN(__ldg)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState))
    .set_attr<TVectorizable>("TVectorizable", true);

TIR_DEFINE_PPU_BUILTIN(__ldcv)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState))
    .set_attr<TVectorizable>("TVectorizable", true);

TIR_DEFINE_PPU_BUILTIN(__ldcg)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState))
    .set_attr<TVectorizable>("TVectorizable", true);

TIR_DEFINE_PPU_BUILTIN(__ldcs)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState))
    .set_attr<TVectorizable>("TVectorizable", true);

TIR_DEFINE_PPU_BUILTIN(__ldca)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState))
    .set_attr<TVectorizable>("TVectorizable", true);

// Explicit PPU cached global stores.
TIR_DEFINE_PPU_BUILTIN(__stwt).set_num_inputs(-1).set_attr<TCallEffectKind>(
    "TCallEffectKind", Integer(CallEffectKind::kOpaque));

TIR_DEFINE_PPU_BUILTIN(__stcg).set_num_inputs(-1).set_attr<TCallEffectKind>(
    "TCallEffectKind", Integer(CallEffectKind::kOpaque));

TIR_DEFINE_PPU_BUILTIN(__stcs).set_num_inputs(-1).set_attr<TCallEffectKind>(
    "TCallEffectKind", Integer(CallEffectKind::kOpaque));

TIR_DEFINE_PPU_BUILTIN(__stwb).set_num_inputs(-1).set_attr<TCallEffectKind>(
    "TCallEffectKind", Integer(CallEffectKind::kOpaque));

#undef TIR_DEFINE_PPU_BUILTIN

} // namespace ppu
} // namespace tl
} // namespace tvm
