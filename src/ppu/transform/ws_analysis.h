/*!
 * \file ws_analysis.h
 * \brief Analysis helpers for PPU producer/consumer warp specialization.
 */
#ifndef TVM_TL_PPU_TRANSFORM_WS_ANALYSIS_H_
#define TVM_TL_PPU_TRANSFORM_WS_ANALYSIS_H_

#include <tvm/target/target.h>
#include <tvm/tirx/buffer.h>
#include <tvm/tirx/stmt.h>

#include "op/copy.h"
#include "ppu/op/copy.h"

namespace tvm {
namespace tl {
namespace ppu {

using namespace tirx;

enum class PPUWSTileStmtKind {
  kCpAsyncProducer,
  kAiuProducer,
  kConsumer,
};

struct PPUWSCopyClassification {
  PPUWSTileStmtKind kind = PPUWSTileStmtKind::kConsumer;
  CopyInstSelection selection;
};

// Classify in the same no-implicit-commit/wait context used by WS lowering.
// Explicit preferences remain authoritative; unsupported preferences decline
// the candidate instead of silently selecting another instruction.
PPUWSCopyClassification
ClassifyPPUWSCopy(const Copy &copy, Target target, int producer_threads,
                  const Map<Var, Layout> &annotated_layouts);

bool IsPPUWSProducer(PPUWSTileStmtKind kind);

void FlattenPPUWSSeqStmt(const Stmt &stmt, Array<Stmt> *out);

// Includes synchronization, raw async-copy operations, and AIU instructions:
// their explicit protocols cannot be combined with automatically inserted WS.
bool IsPPUWSControlCall(const CallNode *call);

bool HasPPUManualWarpSpecialization(const Stmt &stmt);

} // namespace ppu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_TRANSFORM_WS_ANALYSIS_H_
