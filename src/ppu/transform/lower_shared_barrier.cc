/*!
 * \file lower_shared_barrier.cc
 * \brief Initialize PPU shared-memory barriers before their common body.
 */

#include "support/check.h"
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

namespace tvm {
namespace tl {

namespace attr {
constexpr const char *kBarrierInit = "barrier_init";
} // namespace attr

using namespace tirx;
using namespace ffi;

class PPUSharedBarrierAllocationValidator : public StmtExprVisitor {
public:
  static void Validate(const Stmt &body) {
    PPUSharedBarrierAllocationValidator validator;
    validator.VisitStmt(body);
  }

private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        PPUSharedBarrierAllocationValidator nested;
        nested.VisitStmt(op->body);
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    ++loop_depth_;
    StmtExprVisitor::VisitStmt_(op);
    --loop_depth_;
  }

  void VisitStmt_(const WhileNode *op) final {
    ++loop_depth_;
    StmtExprVisitor::VisitStmt_(op);
    --loop_depth_;
  }

  void VisitStmt_(const SBlockNode *op) final {
    bool outermost = block_depth_ == 0;
    if (!outermost && loop_depth_ > 0) {
      for (const Buffer &buffer : op->alloc_buffers) {
        ICHECK(buffer.scope() != "shared.barrier")
            << "Nested shared.barrier allocation " << buffer->name
            << " under For/While cannot be hoisted; allocate the barrier at "
               "kernel scope.";
      }
    }
    ++block_depth_;
    StmtExprVisitor::VisitStmt_(op);
    --block_depth_;
  }

  int block_depth_{0};
  int loop_depth_{0};
};

class PPUSharedBarrierAllocationHoister : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt body) {
    // Validate before mutation so rejected loop-nested allocations leave the
    // input IR unchanged.
    PPUSharedBarrierAllocationValidator::Validate(body);
    PPUSharedBarrierAllocationHoister hoister;
    return hoister(std::move(body));
  }

private:
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        PPUSharedBarrierAllocationHoister nested;
        AttrStmt attr = GetRef<AttrStmt>(op);
        attr.CopyOnWrite()->body = nested(op->body);
        return attr;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    bool outermost = block_depth_ == 0;
    ++block_depth_;
    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    --block_depth_;

    if (outermost) {
      if (hoisted_buffers_.empty()) {
        return block;
      }
      Map<Var, Array<PrimExpr>> init_map;
      if (block->annotations.count(attr::kBarrierInit)) {
        init_map = Downcast<Map<Var, Array<PrimExpr>>>(
            block->annotations.Get(attr::kBarrierInit).value());
      }
      auto *block_ptr = block.CopyOnWrite();
      for (const Buffer &buffer : hoisted_buffers_) {
        ICHECK(hoisted_init_.count(buffer->data));
        ICHECK(!init_map.count(buffer->data));
        init_map.Set(buffer->data, hoisted_init_.at(buffer->data));
        block_ptr->alloc_buffers.push_back(buffer);
      }
      auto annotations = block_ptr->annotations;
      annotations.Set(attr::kBarrierInit, init_map);
      block_ptr->annotations = std::move(annotations);
      hoisted_buffers_.clear();
      hoisted_init_.clear();
      return block;
    }

    bool has_barrier = false;
    for (const Buffer &buffer : block->alloc_buffers) {
      has_barrier = has_barrier || buffer.scope() == "shared.barrier";
    }
    if (!has_barrier) {
      return block;
    }

    ICHECK(block->annotations.count(attr::kBarrierInit))
        << "barrier_init is not defined for a nested shared.barrier "
           "allocation.";
    auto init_map = Downcast<Map<Var, Array<PrimExpr>>>(
        block->annotations.Get(attr::kBarrierInit).value());
    Array<Buffer> retained_buffers;
    for (const Buffer &buffer : block->alloc_buffers) {
      if (buffer.scope() != "shared.barrier") {
        retained_buffers.push_back(buffer);
        continue;
      }
      ICHECK(init_map.count(buffer->data))
          << "Barrier buffer " << buffer->name
          << " is missing from the barrier_init annotation.";
      Array<PrimExpr> arrive_counts = init_map.at(buffer->data);
      for (const PrimExpr &count : arrive_counts) {
        ICHECK(count.as<IntImmNode>())
            << "Nested shared.barrier arrival counts must be constant before "
               "they can be initialized in the kernel scope.";
      }
      hoisted_buffers_.push_back(buffer);
      hoisted_init_.Set(buffer->data, arrive_counts);
      init_map.erase(buffer->data);
    }

    auto *block_ptr = block.CopyOnWrite();
    block_ptr->alloc_buffers = std::move(retained_buffers);
    auto annotations = block_ptr->annotations;
    if (init_map.empty()) {
      annotations.erase(attr::kBarrierInit);
    } else {
      annotations.Set(attr::kBarrierInit, init_map);
    }
    block_ptr->annotations = std::move(annotations);
    return block;
  }

  int block_depth_{0};
  Array<Buffer> hoisted_buffers_;
  Map<Var, Array<PrimExpr>> hoisted_init_;
};

class PPUSharedBarrierRewriter : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt body) {
    PPUSharedBarrierRewriter rewriter;
    return rewriter(
        PPUSharedBarrierAllocationHoister::Rewrite(std::move(body)));
  }

private:
  static void RejectClusterBarrier(const Buffer &buffer) {
    if (buffer.scope() == "shared.cluster_barrier") {
      LOG(FATAL) << "PPU LowerSharedBarrier does not support "
                    "shared.cluster_barrier.";
    }
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    RejectClusterBarrier(op->buffer);
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    SBlock block = GetRef<SBlock>(op);
    Array<Buffer> barrier_buffers;
    for (const Buffer &buffer : op->alloc_buffers) {
      RejectClusterBarrier(buffer);
      if (buffer.scope() == "shared.barrier") {
        barrier_buffers.push_back(buffer);
      }
    }

    if (barrier_buffers.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }

    ICHECK(thread_var_x_.defined())
        << "PPU shared barrier initialization requires a threadIdx.x binding.";
    ICHECK(op->annotations.count(attr::kBarrierInit))
        << "barrier_init is not defined for a shared.barrier allocation.";
    auto barrier_init_map = op->annotations.Get(attr::kBarrierInit)
                                ->as<Map<Var, Array<PrimExpr>>>()
                                .value();

    Array<Stmt> init_calls;
    for (const Buffer &buffer : barrier_buffers) {
      ICHECK(barrier_init_map.count(buffer->data))
          << "Barrier buffer " << buffer->name
          << " is missing from the barrier_init annotation.";
      ICHECK_EQ(buffer->shape.size(), 1)
          << "PPU shared barrier buffers must be one-dimensional.";
      const auto *buffer_size = buffer->shape[0].as<IntImmNode>();
      ICHECK(buffer_size != nullptr)
          << "PPU shared barrier buffer size must be constant.";
      Array<PrimExpr> arrive_counts = barrier_init_map.at(buffer->data);
      ICHECK_EQ(arrive_counts.size(), static_cast<size_t>(buffer_size->value))
          << "The number of arrive counts must match the barrier buffer size "
             "for "
          << buffer->name << ".";

      for (size_t i = 0; i < arrive_counts.size(); ++i) {
        Call init =
            Call(DataType::Handle(), builtin::ptx_init_barrier_thread_count(),
                 {BufferLoad(buffer,
                             {IntImm(DataType::Int(32), static_cast<int>(i))}),
                  arrive_counts[i]});
        init_calls.push_back(Evaluate(init));
      }
    }

    if (init_calls.empty()) {
      return block;
    }

    Stmt init_body =
        init_calls.size() == 1 ? init_calls[0] : SeqStmt(init_calls);
    PrimExpr init_guard = EQ(thread_var_x_->var, IntImm(DataType::Int(32), 0));
    if (thread_var_y_.defined()) {
      init_guard =
          init_guard && EQ(thread_var_y_->var, IntImm(DataType::Int(32), 0));
    }
    if (thread_var_z_.defined()) {
      init_guard =
          init_guard && EQ(thread_var_z_->var, IntImm(DataType::Int(32), 0));
    }
    Array<Stmt> new_body;
    new_body.push_back(IfThenElse(init_guard, init_body, Stmt()));
    new_body.push_back(
        Evaluate(Call(DataType::Handle(), builtin::tvm_storage_sync(),
                      {StringImm("shared")})));
    new_body.push_back(block->body);
    block.CopyOnWrite()->body = SeqStmt(new_body);

    return StmtExprMutator::VisitStmt_(block.get());
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      IterVar *thread_var = nullptr;
      if (iv->thread_tag == "threadIdx.x") {
        thread_var = &thread_var_x_;
      } else if (iv->thread_tag == "threadIdx.y" && !is_one(op->value)) {
        thread_var = &thread_var_y_;
      } else if (iv->thread_tag == "threadIdx.z" && !is_one(op->value)) {
        thread_var = &thread_var_z_;
      }
      if (thread_var != nullptr) {
        IterVar old_thread = *thread_var;
        *thread_var = iv;
        Stmt result = StmtExprMutator::VisitStmt_(op);
        *thread_var = old_thread;
        return result;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  IterVar thread_var_x_;
  IterVar thread_var_y_;
  IterVar thread_var_z_;
};

namespace transform {
using namespace tirx::transform;

static tvm::transform::Pass PpuLowerSharedBarrier() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    f.CopyOnWrite()->body = PPUSharedBarrierRewriter::Rewrite(f->body);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ppu.LowerSharedBarrier", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.transform.LowerSharedBarrier",
                        PpuLowerSharedBarrier);
}

} // namespace transform
} // namespace tl
} // namespace tvm
