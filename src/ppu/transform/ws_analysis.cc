/*!
 * \file ws_analysis.cc
 * \brief Analysis helpers for PPU producer/consumer warp specialization.
 */

#include "./ws_analysis.h"

#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "op/builtin.h"
#include "op/utils.h"
#include "ppu/op/builtin.h"

namespace tvm {
namespace tl {
namespace ppu {

using namespace ffi;

namespace {

class ManualWSDetector : public StmtExprVisitor {
public:
  static bool Detect(const Stmt &stmt) {
    ManualWSDetector detector;
    detector(stmt);
    return detector.found_;
  }

private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == "warp_specialize" ||
        op->attr_key == tl::attr::kWarpSpecializationScope) {
      found_ = true;
      return;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  bool found_{false};
};

} // namespace

PPUWSCopyClassification
ClassifyPPUWSCopy(const Copy &copy, Target target, int producer_threads,
                  const Map<Var, Layout> &annotated_layouts) {
  PPUWSCopyClassification result;
  if (!copy.defined() || !IsGlobalBuffer(copy->src) ||
      !IsSharedBuffer(copy->dst) || copy->src->dtype != copy->dst->dtype) {
    result.selection = {
        CopyInst::kInvalid, false,
        "PPU WS producers must be same-dtype global->shared copies"};
    return result;
  }
  bool prefer_cp_async = false;
  if (auto prefer = copy->annotations.Get("prefer_instruction")) {
    const auto *name = prefer.value().as<StringImmNode>();
    prefer_cp_async = name != nullptr && name->value == "cp_async";
    if (name != nullptr && name->value != "cp_async" && name->value != "aiu") {
      result.selection = {
          CopyInst::kInvalid, false,
          "PPU WS producers require automatic, cp.async, or AIU copies"};
      return result;
    }
  }

  const bool automatic = !copy->annotations.count("prefer_instruction");
  bool explicit_async_semantics = false;
  for (const char *key : {"is_async_copy", "force_cp_async",
                          attr::kAsyncCopyNoImplicitCommitWait}) {
    if (auto value = copy->annotations.Get(key)) {
      if (const auto *flag = value.value().as<IntImmNode>()) {
        explicit_async_semantics = explicit_async_semantics || flag->value != 0;
      }
    }
  }
  bool enable_async_copy = tvm::transform::PassContext::Current()
                               ->GetConfig<Bool>(kEnableAsyncCopy, Bool(true))
                               .value();
  if (!explicit_async_semantics && !enable_async_copy &&
      (automatic || prefer_cp_async)) {
    result.selection = {
        CopyInst::kInvalid, false,
        "Automatic and preferred cp.async PPU WS copies require "
        "tl.enable_async_copy"};
    return result;
  }

  // Sub-byte asynchronous legality depends on the inferred shared layout.
  if (automatic && copy->src->dtype.bits() < 8) {
    result.selection = {
        CopyInst::kInvalid, false,
        "Automatic sub-byte PPU WS copies use non-WS layout fallback"};
    return result;
  }

  // SelectCopyInstForLowering gives no-implicit copies the WS-specific choice:
  // AIU when enabled and eligible, otherwise cp.async. Clone only the operator
  // metadata so classification does not mutate the input PrimFunc.
  ObjectPtr<CopyNode> probe = make_object<CopyNode>(*copy.get());
  probe->annotations.Set(attr::kAsyncCopyNoImplicitCommitWait,
                         IntImm(DataType::Int(32), 1));
  CopyAnalysisContext ctx;
  ctx.target = std::move(target);
  result.selection = SelectCopyInstForLowering(*probe, ctx);
  if (!result.selection.supported) {
    result.kind = PPUWSTileStmtKind::kConsumer;
    return result;
  }

  if (result.selection.inst == CopyInst::kCPAsync ||
      (automatic && result.selection.inst == CopyInst::kAiuLoad)) {
    if (PPUWSCopyRequiresSynchronousCPAsync(*probe, producer_threads,
                                            annotated_layouts)) {
      result.kind = PPUWSTileStmtKind::kConsumer;
      result.selection = {
          CopyInst::kInvalid, false,
          "PPU WS copy requires synchronous cp.async transaction lowering"};
      return result;
    }
  }

  if (result.selection.inst == CopyInst::kCPAsync) {
    result.kind = PPUWSTileStmtKind::kCpAsyncProducer;
  } else if (result.selection.inst == CopyInst::kAiuLoad) {
    result.kind = PPUWSTileStmtKind::kAiuProducer;
  } else {
    result.kind = PPUWSTileStmtKind::kConsumer;
  }
  return result;
}

bool IsPPUWSProducer(PPUWSTileStmtKind kind) {
  return kind == PPUWSTileStmtKind::kCpAsyncProducer ||
         kind == PPUWSTileStmtKind::kAiuProducer;
}

void FlattenPPUWSSeqStmt(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    for (const Stmt &child : seq->seq) {
      FlattenPPUWSSeqStmt(child, out);
    }
  } else {
    out->push_back(stmt);
  }
}

bool IsPPUWSControlCall(const CallNode *call) {
  return call->op.same_as(mbarrier_wait_parity()) ||
         call->op.same_as(mbarrier_expect_tx()) ||
         call->op.same_as(builtin::ptx_arrive_barrier()) ||
         call->op.same_as(tl::ptx_arrive_cluster_barrier()) ||
         call->op.same_as(builtin::ptx_arrive_barrier_expect_tx()) ||
         call->op.same_as(tl::named_barrier_arrive()) ||
         call->op.same_as(tl::ptx_fence_barrier_init()) ||
         call->op.same_as(builtin::ptx_cp_async_barrier()) ||
         call->op.same_as(tl::ptx_cp_async_barrier_noinc()) ||
         call->op.same_as(builtin::ptx_commit_group()) ||
         call->op.same_as(builtin::ptx_wait_group()) ||
         call->op.same_as(builtin::ptx_cp_async()) ||
         call->op.same_as(tl::ptx_cp_async()) ||
         call->op.same_as(tl::ppu_aiu_load()) ||
         call->op.same_as(builtin::tvm_storage_sync()) ||
         call->op.same_as(tl::sync_grid()) ||
         call->op.same_as(tl::syncthreads_count()) ||
         call->op.same_as(tl::syncthreads_and()) ||
         call->op.same_as(tl::syncthreads_or());
}

bool HasPPUManualWarpSpecialization(const Stmt &stmt) {
  return ManualWSDetector::Detect(stmt);
}

} // namespace ppu
} // namespace tl
} // namespace tvm
