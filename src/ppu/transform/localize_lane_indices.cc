/*!
 * \file localize_lane_indices.cc
 * \brief Shorten live ranges of lane-dependent addresses in PPU serial loops.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "ppu/op/builtin.h"
#include "ppu/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kWarpSize = 32;

class LaneIndexLocalizer : public StmtExprMutator {
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tirx::attr::thread_extent ||
        Downcast<IterVar>(op->node)->thread_tag != "threadIdx.x") {
      return StmtExprMutator::VisitStmt_(op);
    }
    Var tx = Downcast<IterVar>(op->node)->var;
    const auto *extent = op->value.as<IntImmNode>();
    // With partial rows, lane ID also depends on threadIdx.y/z.
    if (!extent || extent->value <= 0 || extent->value % kWarpSize ||
        tx.dtype() != DataType::Int(32)) {
      return GetRef<Stmt>(op);
    }
    auto saved_tx = std::exchange(tx_, tx);
    auto saved_local = std::exchange(local_, std::nullopt);
    Stmt result = StmtExprMutator::VisitStmt_(op);
    local_ = saved_local;
    tx_ = saved_tx;
    return result;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (!tx_.has_value() || op->kind != ForKind::kSerial) {
      return StmtExprMutator::VisitStmt_(op);
    }
    // Only the body can reference the new binding. Bounds belong to the
    // enclosing scope, and inner serial loops get their own lane read.
    Var tx = tx_.value();
    auto outer = std::exchange(local_, Var("addr_tx", tx.dtype()));
    bool outer_used = std::exchange(used_, false);
    Stmt body = VisitStmt(op->body);
    if (used_) {
      PrimExpr lane = Call(DataType::UInt(32), ppu_read_laneid(), {});
      PrimExpr index = (tx & -kWarpSize) | cast(tx.dtype(), lane);
      body = SeqStmt::Flatten(Bind(local_.value(), index), body);
    }
    local_ = outer;
    used_ = outer_used;
    if (body.same_as(op->body)) {
      return GetRef<Stmt>(op);
    }
    auto loop = GetRef<For>(op);
    loop.CopyOnWrite()->body = std::move(body);
    return loop;
  }

  // Each access controls its own address scope. For example, in
  // global[local[tx] + tx] only the outer addition should use addr_tx.
  Array<PrimExpr> VisitIndices(Buffer buffer, Array<PrimExpr> indices) {
    auto scope = buffer.scope();
    bool eligible =
        local_.has_value() &&
        (scope == "global" || scope == "shared" || scope == "shared.dyn");
    bool saved = std::exchange(in_address_, eligible);
    indices.MutateByApply([&](PrimExpr index) { return VisitExpr(index); });
    in_address_ = saved;
    return indices;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    if (in_address_ && tx_.value().same_as(GetRef<Var>(op))) {
      used_ = true;
      return local_.value();
    }
    return GetRef<Var>(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto indices = VisitIndices(op->buffer, op->indices);
    if (indices.same_as(op->indices)) {
      return GetRef<PrimExpr>(op);
    }
    return BufferLoad(op->buffer, indices, op->predicate, op->span);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto value = VisitExpr(op->value);
    auto indices = VisitIndices(op->buffer, op->indices);
    if (value.same_as(op->value) && indices.same_as(op->indices)) {
      return GetRef<Stmt>(op);
    }
    return BufferStore(op->buffer, value, indices, op->predicate, op->span);
  }

  Optional<Var> tx_;
  Optional<Var> local_;
  bool in_address_{false};
  bool used_{false};
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass LocalizeLaneIndices() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPPU(target.value()) ||
        target.value()
                ->GetAttr<Integer>("thread_warp_size", 0)
                .value()
                ->value != kWarpSize) {
      return f;
    }
    auto *node = f.CopyOnWrite();
    node->body = LaneIndexLocalizer()(node->body);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ppu.LocalizeLaneIndices", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.transform.LocalizeLaneIndices",
                        LocalizeLaneIndices);
}

} // namespace tl
} // namespace tvm
