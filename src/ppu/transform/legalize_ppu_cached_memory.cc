/*!
 * \file legalize_ppu_cached_memory.cc
 * \brief PPU-specific legalization passes for explicit cached global memory
 *        intrinsics (tl.ppu.__ld* and tl.ppu.__st*).
 *
 * Keeps all PPU cached-access boundary guards, tail lowering, elem_offset
 * pointer lowering, and vectorized-loop sanitization inside the PPU pass
 * pipeline so common transform passes stay untouched.
 */

#include "support/check.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "arith/ir_mutator_with_analyzer.h"
#include "backend/common/target_utils.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "ppu/op/builtin.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"

#include <optional>
#include <unordered_map>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

struct CachedAccessBounds {
  Array<PrimExpr> outer_conditions;
  bool has_ramp{false};
  bool ramp_needs_guard{false};
  PrimExpr ramp_base;
  int64_t ramp_lanes{1};
  PrimExpr ramp_dim_extent;
  PrimExpr ramp_full_cond;
};

struct UnwrappedLoad {
  Optional<BufferLoad> load;
  Optional<PrimExpr> safe_val;
};

UnwrappedLoad UnwrapSafeLoadArg(const PrimExpr &expr) {
  if (const auto *bl = expr.as<BufferLoadNode>()) {
    return {GetRef<BufferLoad>(bl), Optional<PrimExpr>()};
  }
  if (const auto *call = expr.as<CallNode>()) {
    if (call->op.same_as(tl::access_ptr()) && call->args.size() == 3U) {
      if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
        return {GetRef<BufferLoad>(bl), Optional<PrimExpr>()};
      }
    }
    if (call->op.same_as(builtin::if_then_else()) && call->args.size() == 3U) {
      UnwrappedLoad inner = UnwrapSafeLoadArg(call->args[1]);
      if (inner.load.defined()) {
        if (!inner.safe_val.defined()) {
          inner.safe_val = call->args[2];
        }
        return inner;
      }
    }
  }
  return {Optional<BufferLoad>(), Optional<PrimExpr>()};
}

PrimExpr LinearOffsetWithElemOffset(const BufferLoad &load) {
  Buffer buffer = load->buffer;
  ICHECK(buffer.defined());
  int ndim = static_cast<int>(buffer->shape.size());
  ICHECK_EQ(static_cast<int>(load->indices.size()), ndim)
      << "PPU cached store expects indices matching buffer rank";

  Array<PrimExpr> base_indices;
  base_indices.reserve(ndim);
  for (int i = 0; i < ndim; ++i) {
    PrimExpr idx = load->indices[i];
    if (const auto *ramp = idx.as<RampNode>()) {
      idx = ramp->base;
    } else if (const auto *bcast = idx.as<BroadcastNode>()) {
      idx = bcast->value;
    }
    base_indices.push_back(idx);
  }
  Array<PrimExpr> flat = buffer->ElemOffset(base_indices);
  ICHECK_EQ(flat.size(), 1U)
      << "PPU cached store expects flat 1D global buffer layout";
  return flat[0];
}

class PPUCachedMemoryLegalizer : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Substitute(PrimFunc f, bool enable_safe_check) {
    arith::Analyzer analyzer;
    PPUCachedMemoryLegalizer rewriter(&analyzer, enable_safe_check);
    for (const auto &[_, buffer] : f->buffer_map) {
      rewriter.buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = rewriter.VisitStmt(f->body);
    return f;
  }

private:
  PPUCachedMemoryLegalizer(arith::Analyzer *analyzer, bool enable_safe_check)
      : arith::IRMutatorWithAnalyzer(analyzer),
        enable_safe_check_(enable_safe_check) {}

  bool CanProveUpperBound(const PrimExpr &index, const PrimExpr &shape_dim) {
    PrimExpr upper_cond = index < shape_dim;
    bool can_prove = false;
    try {
      can_prove =
          analyzer_->CanProve(upper_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove = false;
    }
    if (!can_prove) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(index);
      arith::ConstIntBound shape_bound = analyzer_->const_int_bound(shape_dim);
      if (index_bound->max_value < shape_bound->min_value) {
        can_prove = true;
      }
    }
    return can_prove;
  }

  bool CanProveLowerBound(const PrimExpr &index) {
    PrimExpr lower_cond = index >= make_const(index.dtype(), 0);
    bool can_prove = false;
    try {
      can_prove =
          analyzer_->CanProve(lower_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove = false;
    }
    if (!can_prove) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(index);
      if (index_bound->min_value >= 0) {
        can_prove = true;
      }
    }
    return can_prove;
  }

  CachedAccessBounds CollectCachedAccessBounds(const BufferLoad &load) {
    CachedAccessBounds bounds;
    if (load->buffer.scope() != "global" ||
        load->indices.size() != load->buffer->shape.size()) {
      return bounds;
    }
    for (size_t i = 0; i < load->indices.size(); ++i) {
      PrimExpr index = load->indices[i];
      PrimExpr shape_dim = load->buffer->shape[i];
      if (const auto *ramp = index.as<RampNode>()) {
        const auto *lanes_imm = ramp->lanes.as<IntImmNode>();
        const auto *stride_imm = ramp->stride.as<IntImmNode>();
        if (lanes_imm != nullptr && lanes_imm->value > 1 &&
            stride_imm != nullptr && stride_imm->value == 1 &&
            !bounds.has_ramp) {
          bounds.has_ramp = true;
          bounds.ramp_base = ramp->base;
          bounds.ramp_lanes = lanes_imm->value;
          bounds.ramp_dim_extent = shape_dim;
          PrimExpr last_elem =
              ramp->base + make_const(ramp->base.dtype(), lanes_imm->value - 1);
          bool low_ok = CanProveLowerBound(ramp->base);
          bool high_ok = CanProveUpperBound(last_elem, shape_dim);
          if (!low_ok || !high_ok) {
            bounds.ramp_needs_guard = true;
            PrimExpr cond;
            if (!low_ok) {
              cond = (ramp->base >= make_const(ramp->base.dtype(), 0));
            }
            if (!high_ok) {
              PrimExpr upper = (last_elem < shape_dim);
              cond = cond.defined() ? tirx::And(cond, upper) : upper;
            }
            bounds.ramp_full_cond = analyzer_->Simplify(cond);
          }
          continue;
        }
      }
      if (!CanProveUpperBound(index, shape_dim)) {
        bounds.outer_conditions.push_back(index < shape_dim);
      }
      if (!CanProveLowerBound(index)) {
        bounds.outer_conditions.push_back(index >=
                                          make_const(index.dtype(), 0));
      }
    }
    return bounds;
  }

  PrimExpr GetSafeValue(const Buffer &buffer) const {
    if (annotated_safe_value_map_.count(buffer)) {
      return annotated_safe_value_map_[buffer];
    }
    if (annotated_safe_value_by_data_.count(buffer->data)) {
      return annotated_safe_value_by_data_[buffer->data];
    }
    return make_zero(buffer->dtype);
  }

  BufferLoad VisitBufferLoadIndices(const BufferLoad &load) {
    Array<PrimExpr> new_indices = load->indices.Map(
        [this](const PrimExpr &idx) { return this->VisitExpr(idx); });
    Optional<PrimExpr> new_pred = load->predicate;
    if (load->predicate.defined()) {
      new_pred = this->VisitExpr(load->predicate.value());
    }
    if (new_indices.same_as(load->indices) &&
        new_pred.same_as(load->predicate)) {
      return load;
    }
    BufferLoad updated = load;
    auto *writer = updated.CopyOnWrite();
    writer->indices = std::move(new_indices);
    writer->predicate = std::move(new_pred);
    return updated;
  }

  PrimExpr LegalizePPUCachedLoadCall(const CallNode *op,
                                     const BufferLoad &raw_load,
                                     const Optional<PrimExpr> &fallback_safe) {
    ICHECK(IsGlobalBuffer(raw_load->buffer))
        << "PPU cached load intrinsic requires a global buffer, got "
        << raw_load->buffer->name << " (scope=" << raw_load->buffer.scope()
        << ")";
    ICHECK(ppu::IsSupportedPPUCachedElemDType(raw_load->buffer->dtype))
        << "PPU cached load intrinsic does not support sub-byte or bool "
           "element dtype, got "
        << raw_load->buffer->dtype;

    BufferLoad load = VisitBufferLoadIndices(raw_load);
    Call base_call(op->dtype, op->op, {load}, op->annotations, op->span);
    if (!enable_safe_check_) {
      return base_call;
    }

    CachedAccessBounds bounds = CollectCachedAccessBounds(load);
    if (!bounds.ramp_needs_guard && bounds.outer_conditions.empty()) {
      return base_call;
    }

    PrimExpr safe_elem = GetSafeValue(load->buffer);
    if (!annotated_safe_value_map_.count(load->buffer) &&
        !annotated_safe_value_by_data_.count(load->buffer->data) &&
        fallback_safe.defined()) {
      PrimExpr unwrapped_safe = fallback_safe.value();
      if (const auto *bcast = unwrapped_safe.as<BroadcastNode>()) {
        unwrapped_safe = bcast->value;
      }
      if (unwrapped_safe.dtype().is_scalar()) {
        safe_elem = unwrapped_safe;
      }
    }
    if (safe_elem.dtype() != load->buffer->dtype) {
      safe_elem = Cast(load->buffer->dtype, safe_elem);
    }
    safe_elem = analyzer_->Simplify(safe_elem);

    PrimExpr value = base_call;
    if (bounds.ramp_needs_guard) {
      Call tail_call(op->dtype, op->op,
                     {load, cast(DataType::Int(64), bounds.ramp_base),
                      cast(DataType::Int(64), bounds.ramp_dim_extent),
                      safe_elem},
                     op->annotations, op->span);
      value = if_then_else(bounds.ramp_full_cond, value, tail_call);
    }
    if (!bounds.outer_conditions.empty()) {
      PrimExpr safe_vec = safe_elem;
      if (op->dtype.lanes() > 1) {
        if (safe_vec.dtype() != op->dtype.element_of()) {
          safe_vec = Cast(op->dtype.element_of(), safe_vec);
        }
        safe_vec = Broadcast(safe_vec, op->dtype.lanes());
      } else if (safe_vec.dtype() != op->dtype) {
        safe_vec = Cast(op->dtype, safe_vec);
      }
      safe_vec = analyzer_->Simplify(safe_vec);
      for (const PrimExpr &cond : bounds.outer_conditions) {
        ICHECK(cond.dtype() == DataType::Bool(1))
            << "condition is not a boolean: " << cond;
        value = if_then_else(cond, value, safe_vec);
      }
    }
    return value;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (const auto *op_node = op->op.as<OpNode>()) {
      if (ppu::IsPPUCachedLoadOp(GetRef<Op>(op_node)) &&
          op->args.size() == 1U) {
        UnwrappedLoad unwrapped = UnwrapSafeLoadArg(op->args[0]);
        if (unwrapped.load.defined()) {
          return LegalizePPUCachedLoadCall(op, unwrapped.load.value(),
                                           unwrapped.safe_val);
        }
      }
    }
    return IRMutatorWithAnalyzer::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    BufferLoad load =
        Downcast<BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));
    if (!enable_safe_check_ || !protect_raw_loads_ ||
        load->buffer.scope() != "global") {
      return load;
    }
    CachedAccessBounds bounds = CollectCachedAccessBounds(load);
    if (!bounds.ramp_needs_guard && bounds.outer_conditions.empty()) {
      return load;
    }
    PrimExpr safe_elem = GetSafeValue(load->buffer);
    if (safe_elem.dtype() != load->buffer->dtype) {
      safe_elem = Cast(load->buffer->dtype, safe_elem);
    }
    safe_elem = analyzer_->Simplify(safe_elem);

    auto make_safe_vec = [&]() {
      PrimExpr safe_val = safe_elem;
      if (load->dtype.lanes() > 1) {
        if (safe_val.dtype() != load->dtype.element_of()) {
          safe_val = Cast(load->dtype.element_of(), safe_val);
        }
        safe_val = Broadcast(safe_val, load->dtype.lanes());
      } else if (safe_val.dtype() != load->dtype) {
        safe_val = Cast(load->dtype, safe_val);
      }
      return analyzer_->Simplify(safe_val);
    };

    PrimExpr value = load;
    if (bounds.ramp_needs_guard) {
      if (ppu::IsSupportedPPUCachedElemDType(load->buffer->dtype) &&
          ppu::IsSupportedPPUCachedAccessBytes(load->dtype)) {
        Call tail_call(load->dtype, ppu::__ldca(),
                       {load, cast(DataType::Int(64), bounds.ramp_base),
                        cast(DataType::Int(64), bounds.ramp_dim_extent),
                        safe_elem},
                       {}, load->span);
        value = if_then_else(bounds.ramp_full_cond, value, tail_call);
      } else {
        value = if_then_else(bounds.ramp_full_cond, value, make_safe_vec());
      }
    }
    if (!bounds.outer_conditions.empty()) {
      PrimExpr safe_vec = make_safe_vec();
      for (const PrimExpr &cond : bounds.outer_conditions) {
        value = if_then_else(cond, value, safe_vec);
      }
    }
    return value;
  }

  Stmt WrapWithConditions(const Stmt &stmt,
                          const Array<PrimExpr> &conditions) const {
    Stmt out = stmt;
    for (const PrimExpr &cond : conditions) {
      out = IfThenElse(cond, out);
    }
    return out;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call_node = op->value.as<CallNode>();
    if (call_node == nullptr || !call_node->op.as<OpNode>() ||
        !ppu::IsPPUCachedStoreOp(Downcast<Op>(call_node->op)) ||
        call_node->args.size() != 2U) {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }

    Call call = Downcast<Call>(op->value);
    PrimExpr ptr_arg = call->args[0];

    bool prev_protect = protect_raw_loads_;
    protect_raw_loads_ = true;
    PrimExpr new_val = this->VisitExpr(call->args[1]);
    protect_raw_loads_ = prev_protect;

    Optional<BufferLoad> dst_load;
    PrimExpr lowered_ptr;

    if (const auto *ptr_call = ptr_arg.as<CallNode>()) {
      if (ptr_call->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(ptr_call->args.size(), 3U)
            << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
        auto visit_expr = [this](const PrimExpr &expr) {
          return this->VisitExpr(expr);
        };
        BufferLoad base_load =
            detail::VisitAccessPtrBase(ptr_call->args[0], visit_expr);
        PrimExpr extent = this->VisitExpr(ptr_call->args[1]);
        PrimExpr rw_mask = this->VisitExpr(ptr_call->args[2]);
        Buffer buf = base_load->buffer;
        ICHECK(IsGlobalBuffer(buf))
            << "PPU cached store intrinsic requires a global buffer, got "
            << buf->name << " (scope=" << buf.scope() << ")";
        ICHECK(ppu::IsSupportedPPUCachedElemDType(buf->dtype))
            << "PPU cached store intrinsic does not support sub-byte or bool "
               "element dtype, got "
            << buf->dtype;

        // Lower tl.access_ptr directly to tvm_access_ptr using
        // Buffer::ElemOffset so non-zero buffer->elem_offset views write to the
        // exact view address without modifying common LowerAccessPtr.
        PrimExpr offset = LinearOffsetWithElemOffset(base_load);
        lowered_ptr = Call(DataType::Handle(), builtin::tvm_access_ptr(),
                           {tirx::TypeAnnotation(buf->dtype), buf->data, offset,
                            extent, rw_mask});
        dst_load = base_load;
      } else if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        lowered_ptr = this->VisitExpr(ptr_arg);
        if (ptr_call->args.size() == 5U) {
          if (const auto *var = ptr_call->args[1].as<VarNode>()) {
            Var buf_data = GetRef<Var>(var);
            if (buffer_data_to_buffer_.count(buf_data)) {
              Buffer flat =
                  buffer_data_to_buffer_[buf_data].GetFlattenedBuffer();
              dst_load = BufferLoad(flat, {ptr_call->args[2]});
            }
          }
        }
      }
    }

    if (!lowered_ptr.defined()) {
      lowered_ptr = this->VisitExpr(ptr_arg);
    }

    Call full_call(call->dtype, call->op, {lowered_ptr, new_val},
                   call->annotations, call->span);
    Stmt store_stmt = Evaluate(full_call);

    if (!enable_safe_check_ || !dst_load.defined()) {
      return store_stmt;
    }

    CachedAccessBounds bounds = CollectCachedAccessBounds(dst_load.value());
    if (bounds.ramp_needs_guard) {
      DataType dst_elem_dtype = dst_load.value()->buffer->dtype;
      int64_t val_bits = static_cast<int64_t>(new_val.dtype().bits()) *
                         new_val.dtype().lanes();
      int64_t dst_elem_bits = dst_elem_dtype.bits();
      int64_t dst_elem_bytes = dst_elem_bits / 8;
      bool dst_elem_supported =
          ppu::IsSupportedPPUCachedElemDType(dst_elem_dtype) &&
          (dst_elem_bytes == 1 || dst_elem_bytes == 2 || dst_elem_bytes == 4 ||
           dst_elem_bytes == 8 || dst_elem_bytes == 16);
      ICHECK(dst_elem_supported &&
             val_bits == bounds.ramp_lanes * dst_elem_bits)
          << "PPU cached vector store tail legalization requires byte-aligned "
             "destination elements matching the stored vector width; got "
             "dst_elem="
          << dst_elem_dtype << ", ramp_lanes=" << bounds.ramp_lanes
          << ", val_dtype=" << new_val.dtype();
      Call tail_call(full_call->dtype, full_call->op,
                     {lowered_ptr, new_val,
                      cast(DataType::Int(64), bounds.ramp_base),
                      cast(DataType::Int(64), bounds.ramp_dim_extent),
                      tirx::TypeAnnotation(dst_elem_dtype)},
                     full_call->annotations, full_call->span);
      store_stmt =
          IfThenElse(bounds.ramp_full_cond, store_stmt, Evaluate(tail_call));
    }
    if (!bounds.outer_conditions.empty()) {
      store_stmt = WrapWithConditions(store_stmt, bounds.outer_conditions);
    }
    return store_stmt;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    if (op->annotations.count(attr::kSafeValueMap)) {
      auto map = op->annotations.Get(attr::kSafeValueMap)
                     ->as<Map<Var, PrimExpr>>()
                     .value();
      for (const auto &[var, safe_value] : map) {
        if (buffer_data_to_buffer_.count(var)) {
          annotated_safe_value_map_.Set(buffer_data_to_buffer_[var],
                                        safe_value);
        }
        annotated_safe_value_by_data_.Set(var, safe_value);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  bool enable_safe_check_{true};
  bool protect_raw_loads_{false};
  Map<Var, Buffer> buffer_data_to_buffer_;
  Map<Buffer, PrimExpr> annotated_safe_value_map_;
  Map<Var, PrimExpr> annotated_safe_value_by_data_;
};

class CachedLoadVectorizeChecker : public StmtExprVisitor {
public:
  CachedLoadVectorizeChecker(const Var &loop_var, int64_t lanes,
                             arith::Analyzer *analyzer)
      : loop_var_(loop_var), lanes_(lanes), analyzer_(analyzer) {}

  bool CanVectorize(const Stmt &body) {
    VisitStmt(body);
    return can_vectorize_;
  }

private:
  PrimExpr ExpandLocalBindings(PrimExpr expr) const {
    if (local_bindings_.empty()) {
      return expr;
    }
    return Substitute(expr, local_bindings_);
  }

  void VisitStmt_(const BindNode *op) final {
    VisitExpr(op->value);
    if (!can_vectorize_) {
      return;
    }
    local_bindings_.Set(op->var, ExpandLocalBindings(op->value));
  }

  void VisitExpr_(const LetNode *op) final {
    VisitExpr(op->value);
    if (!can_vectorize_) {
      return;
    }
    bool had_prev = local_bindings_.count(op->var) != 0;
    PrimExpr prev = had_prev ? local_bindings_[op->var] : PrimExpr();
    local_bindings_.Set(op->var, ExpandLocalBindings(op->value));
    VisitExpr(op->body);
    if (had_prev) {
      local_bindings_.Set(op->var, prev);
    } else {
      local_bindings_.erase(op->var);
    }
  }

  void VisitExpr_(const CallNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    if (const auto *op_node = op->op.as<OpNode>()) {
      if (ppu::IsPPUCachedLoadOp(GetRef<Op>(op_node))) {
        if (op->args.size() != 1U || !op->dtype.is_scalar()) {
          can_vectorize_ = false;
          return;
        }
        const auto *bl = op->args[0].as<BufferLoadNode>();
        if (bl == nullptr || bl->predicate.defined() ||
            bl->indices.size() != 1U || !IsGlobalBuffer(bl->buffer) ||
            !ppu::IsSupportedPPUCachedElemDType(bl->buffer->dtype)) {
          can_vectorize_ = false;
          return;
        }
        PrimExpr idx = ExpandLocalBindings(bl->indices[0]);
        if (!UsesVar(idx, [this](const VarNode *v) {
              return v == loop_var_.get();
            })) {
          // Loop-invariant scalar cached load stays scalar during
          // VectorizeLoop and broadcasts cleanly.
          StmtExprVisitor::VisitExpr_(op);
          return;
        }
        PrimExpr zero = make_zero(loop_var_.dtype());
        PrimExpr idx_at_0 =
            analyzer_->Simplify(Substitute(idx, {{loop_var_, zero}}));
        PrimExpr loop_expr = (loop_var_.dtype() == idx.dtype())
                                 ? PrimExpr(loop_var_)
                                 : cast(idx.dtype(), loop_var_);
        PrimExpr diff = analyzer_->Simplify(idx - (idx_at_0 + loop_expr));
        if (!is_zero(diff)) {
          can_vectorize_ = false;
          return;
        }
        if (!ppu::IsSupportedPPUCachedAccessBytes(
                op->dtype.with_lanes(static_cast<int>(lanes_)))) {
          can_vectorize_ = false;
          return;
        }
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  Var loop_var_;
  int64_t lanes_;
  arith::Analyzer *analyzer_;
  Map<Var, PrimExpr> local_bindings_;
  bool can_vectorize_{true};
};

class PPUCachedVectorizedLoopSanitizer : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;
    PPUCachedVectorizedLoopSanitizer sanitizer(&analyzer);
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = sanitizer.VisitStmt(f->body);
    return f;
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(IRMutatorWithAnalyzer::VisitStmt_(op));
    if (loop->kind != ForKind::kVectorized || !is_zero(loop->min)) {
      return loop;
    }
    const auto *extent_imm = loop->extent.as<IntImmNode>();
    if (extent_imm == nullptr || extent_imm->value <= 1) {
      return loop;
    }
    CachedLoadVectorizeChecker checker(loop->loop_var, extent_imm->value,
                                       analyzer_);
    if (!checker.CanVectorize(loop->body)) {
      loop.CopyOnWrite()->kind = ForKind::kSerial;
    }
    return loop;
  }
};

} // namespace

using namespace tirx::transform;

static tvm::transform::Pass LegalizePPUCachedMemory() {
  auto pass_func = [](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (target_opt.defined() && !TargetIsPPU(target_opt.value())) {
      return f;
    }
    bool disable_safe =
        ctx->GetConfig<Bool>(kDisableSafeMemoryLegalize, Bool(false)).value();
    return PPUCachedMemoryLegalizer::Substitute(std::move(f), !disable_safe);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ppu.LegalizePPUCachedMemory", {});
}

static tvm::transform::Pass SanitizePPUCachedVectorizedLoops() {
  auto pass_func = [](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (target_opt.defined() && !TargetIsPPU(target_opt.value())) {
      return f;
    }
    return PPUCachedVectorizedLoopSanitizer::Substitute(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0,
                            "tl.ppu.SanitizePPUCachedVectorizedLoops", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.transform.LegalizePPUCachedMemory",
                        LegalizePPUCachedMemory);
  refl::GlobalDef().def("tl.ppu.transform.SanitizePPUCachedVectorizedLoops",
                        SanitizePPUCachedVectorizedLoops);
}

} // namespace tl
} // namespace tvm
