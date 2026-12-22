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
#include "ppu/op/cache_policy.h"
#include "tir/transforms/ir_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
  bool ramp_bounds_guarded{false};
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

PrimExpr LinearOffsetWithElemOffsetInt64(const BufferLoad &load) {
  Buffer buffer = load->buffer;
  ICHECK(buffer.defined());
  ICHECK(buffer->axis_separators.empty())
      << "PPU cached access expects flat 1D global buffer layout";
  int ndim = static_cast<int>(buffer->shape.size());
  ICHECK_EQ(static_cast<int>(load->indices.size()), ndim)
      << "PPU cached access expects indices matching buffer rank";
  auto extract_base = [](PrimExpr idx) -> PrimExpr {
    if (const auto *ramp = idx.as<RampNode>()) {
      idx = ramp->base;
    } else if (const auto *bcast = idx.as<BroadcastNode>()) {
      idx = bcast->value;
    }
    return cast(DataType::Int(64), idx);
  };
  PrimExpr acc = buffer->elem_offset.defined()
                     ? cast(DataType::Int(64), buffer->elem_offset)
                     : IntImm(DataType::Int(64), 0);
  if (!buffer->strides.empty()) {
    ICHECK_EQ(static_cast<int>(buffer->strides.size()), ndim);
    for (int i = 0; i < ndim; ++i) {
      acc = acc + extract_base(load->indices[i]) *
                      cast(DataType::Int(64), buffer->strides[i]);
    }
  } else {
    PrimExpr stride = IntImm(DataType::Int(64), 1);
    for (int i = ndim - 1; i >= 0; --i) {
      acc = acc + extract_base(load->indices[i]) * stride;
      if (i > 0) {
        stride = stride * cast(DataType::Int(64), buffer->shape[i]);
      }
    }
  }
  return acc;
}

bool IsPureIntegerExpr(const PrimExpr &expr) {
  DataType dt = expr.dtype();
  if (!dt.is_scalar() || (!dt.is_int() && !dt.is_uint())) {
    return false;
  }
  bool pure = true;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (!pure) {
      return;
    }
    if (node.as<BufferLoadNode>() != nullptr) {
      pure = false;
      return;
    }
    if (const auto *call = node.as<CallNode>()) {
      if (SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure) {
        pure = false;
      }
    }
  });
  return pure;
}

PrimExpr ExpandBindings(const PrimExpr &expr,
                        const Map<Var, PrimExpr> &bindings) {
  return bindings.empty() ? expr : tirx::Substitute(expr, bindings);
}

struct ScopedBindingsRestore {
  Map<Var, PrimExpr> *bindings;
  Map<Var, PrimExpr> saved;

  explicit ScopedBindingsRestore(Map<Var, PrimExpr> *b)
      : bindings(b), saved(*b) {}
  ~ScopedBindingsRestore() { *bindings = std::move(saved); }
};

struct ScopedLetBinding {
  Map<Var, PrimExpr> *bindings;
  Var var;
  bool active;
  bool had_prev{false};
  PrimExpr prev;

  ScopedLetBinding(Map<Var, PrimExpr> *b, const Var &v, const PrimExpr &val,
                   bool track = true)
      : bindings(b), var(v), active(track) {
    if (active) {
      had_prev = bindings->count(var) != 0;
      if (had_prev) {
        prev = (*bindings)[var];
      }
      bindings->Set(var, ExpandBindings(val, *bindings));
    }
  }

  ~ScopedLetBinding() {
    if (!active) {
      return;
    }
    if (had_prev) {
      bindings->Set(var, prev);
    } else {
      bindings->erase(var);
    }
  }
};

std::optional<PrimExpr> ExtractUnitStrideBase(const PrimExpr &expr,
                                              const Var &loop_var,
                                              arith::Analyzer *analyzer) {
  if (!expr.dtype().is_scalar() || !loop_var.dtype().is_scalar()) {
    return std::nullopt;
  }
  if (!UsesVar(expr, [&](const VarNode *v) { return v == loop_var.get(); })) {
    return std::nullopt;
  }
  PrimExpr zero = make_zero(loop_var.dtype());
  PrimExpr base =
      analyzer->Simplify(tirx::Substitute(expr, {{loop_var, zero}}));
  PrimExpr loop_expr = (loop_var.dtype() == expr.dtype())
                           ? PrimExpr(loop_var)
                           : cast(expr.dtype(), loop_var);
  PrimExpr diff = analyzer->Simplify(expr - (base + loop_expr));
  if (!is_zero(diff)) {
    return std::nullopt;
  }
  return base;
}

bool IsDisallowedSideEffectCall(const CallNode *call) {
  if (call->op.same_as(builtin::if_then_else())) {
    return false;
  }
  if (const auto *op_node = call->op.as<OpNode>()) {
    if (ppu::IsPPUCachedLoadOp(GetRef<Op>(op_node))) {
      return false;
    }
  }
  return SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure;
}

using VarPolicyMap =
    std::unordered_map<Var, std::string, ObjectPtrHash, ObjectPtrEqual>;

struct ScopedPolicyUpdate {
  VarPolicyMap *map{nullptr};
  Var var;
  bool active{false};
  bool had_prev{false};
  std::string prev;

  ScopedPolicyUpdate(VarPolicyMap *map_in, const AttrStmtNode *op,
                     const char *attr_key) {
    if (op->attr_key != attr_key) {
      return;
    }
    auto var_opt = op->node.as<Var>();
    const auto *str = op->value.as<StringImmNode>();
    if (!var_opt.has_value() || str == nullptr) {
      return;
    }
    map = map_in;
    var = var_opt.value();
    active = true;
    auto it = map->find(var);
    if (it != map->end()) {
      had_prev = true;
      prev = it->second;
    }
    (*map)[var] = str->value;
  }

  ~ScopedPolicyUpdate() {
    if (!active) {
      return;
    }
    if (had_prev) {
      (*map)[var] = std::move(prev);
    } else {
      map->erase(var);
    }
  }
};

bool IsValueReturningAtomicOp(const Op &op) {
  return op.same_as(tl::atomic_load_elem_op()) ||
         op.same_as(tl::atomic_add_ret_elem_op()) ||
         op.same_as(tl::atomic_max_ret_elem_op()) ||
         op.same_as(tl::atomic_min_ret_elem_op());
}

PrimExpr MakeSafeValueForDType(PrimExpr safe_elem, DataType target_dtype,
                               arith::Analyzer *analyzer) {
  if (target_dtype.lanes() > 1) {
    if (safe_elem.dtype() != target_dtype.element_of()) {
      safe_elem = Cast(target_dtype.element_of(), safe_elem);
    }
    safe_elem = Broadcast(safe_elem, target_dtype.lanes());
  } else if (safe_elem.dtype() != target_dtype) {
    safe_elem = Cast(target_dtype, safe_elem);
  }
  return analyzer->Simplify(safe_elem);
}

std::pair<PrimExpr, PrimExpr> MakeTailRange(const CachedAccessBounds &bounds) {
  if (bounds.ramp_bounds_guarded) {
    return {cast(DataType::Int(64), bounds.ramp_base),
            cast(DataType::Int(64), bounds.ramp_dim_extent)};
  }
  return {IntImm(DataType::Int(64), 0),
          IntImm(DataType::Int(64), bounds.ramp_lanes)};
}

PrimExpr WrapExprWithGuards(PrimExpr value,
                            const Array<PrimExpr> &outer_conditions,
                            const Array<PrimExpr> &index_guard_conds,
                            const PrimExpr &safe_vec) {
  for (const PrimExpr &cond : outer_conditions) {
    ICHECK(cond.dtype() == DataType::Bool(1))
        << "condition is not a boolean: " << cond;
    value = if_then_else(cond, value, safe_vec);
  }
  for (int i = static_cast<int>(index_guard_conds.size()) - 1; i >= 0; --i) {
    const PrimExpr &cond = index_guard_conds[i];
    ICHECK(cond.dtype() == DataType::Bool(1))
        << "condition is not a boolean: " << cond;
    value = if_then_else(cond, value, safe_vec);
  }
  return value;
}

class PPUCachedMutatorBase : public arith::IRMutatorWithAnalyzer {
protected:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Stmt VisitStmt_(const AttrStmtNode *op) override {
    ScopedPolicyUpdate load_guard(&active_load_policy_, op,
                                  ppu::kAttrLoadCachePolicy);
    ScopedPolicyUpdate store_guard(&active_store_policy_, op,
                                   ppu::kAttrStoreCachePolicy);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const BindNode *op) override {
    Stmt visited = IRMutatorWithAnalyzer::VisitStmt_(op);
    if (const auto *bind = visited.as<BindNode>()) {
      if (IsPureIntegerExpr(bind->value)) {
        local_bindings_.Set(bind->var,
                            ExpandBindings(bind->value, local_bindings_));
      }
    }
    return visited;
  }

  Stmt VisitStmt_(const SeqStmtNode *op) override {
    ScopedBindingsRestore guard(&local_bindings_);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const ForNode *op) override {
    ScopedBindingsRestore guard(&local_bindings_);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) override {
    PrimExpr condition = this->VisitExpr(op->condition);
    PrimExpr real_cond = ppu::UnwrapLikely(condition);
    bool is_bool_cond = real_cond.dtype().is_bool();
    Stmt then_case;
    {
      ScopedBindingsRestore guard(&local_bindings_);
      if (is_bool_cond) {
        With<arith::ConstraintContext> ctx(analyzer_, real_cond);
        then_case = this->VisitStmt(op->then_case);
      } else {
        then_case = this->VisitStmt(op->then_case);
      }
    }
    Optional<Stmt> else_case = std::nullopt;
    if (op->else_case.defined()) {
      ScopedBindingsRestore guard(&local_bindings_);
      if (is_bool_cond) {
        With<arith::ConstraintContext> ctx(
            analyzer_, analyzer_->rewrite_simplify(tirx::Not(real_cond)));
        else_case = this->VisitStmt(op->else_case.value());
      } else {
        else_case = this->VisitStmt(op->else_case.value());
      }
    }
    if (condition.same_as(op->condition) && then_case.same_as(op->then_case) &&
        else_case.same_as(op->else_case)) {
      return GetRef<Stmt>(op);
    }
    return IfThenElse(condition, then_case, else_case, op->span);
  }

  PrimExpr VisitExpr_(const LetNode *op) override {
    PrimExpr val = this->VisitExpr(op->value);
    ScopedLetBinding guard(&local_bindings_, op->var, val,
                           IsPureIntegerExpr(val));
    PrimExpr body = this->VisitExpr(op->body);
    if (val.same_as(op->value) && body.same_as(op->body)) {
      return GetRef<PrimExpr>(op);
    }
    return Let(op->var, val, body, op->span);
  }

  Map<Var, PrimExpr> local_bindings_;
  VarPolicyMap active_load_policy_;
  VarPolicyMap active_store_policy_;
};

class PPUCachedMemoryLegalizer : public PPUCachedMutatorBase {
public:
  static PrimFunc Substitute(PrimFunc f, bool enable_safe_check) {
    arith::Analyzer analyzer;
    PPUCachedMemoryLegalizer rewriter(&analyzer, enable_safe_check);
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = rewriter.VisitStmt(f->body);
    return f;
  }

private:
  PPUCachedMemoryLegalizer(arith::Analyzer *analyzer, bool enable_safe_check)
      : PPUCachedMutatorBase(analyzer), enable_safe_check_(enable_safe_check) {}

  bool CanProveUpperBound(const PrimExpr &index, const PrimExpr &shape_dim) {
    PrimExpr exp_index = ExpandBindings(index, local_bindings_);
    PrimExpr exp_shape = ExpandBindings(shape_dim, local_bindings_);
    PrimExpr upper_cond = exp_index < exp_shape;
    bool can_prove = false;
    try {
      can_prove =
          analyzer_->CanProve(upper_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove = false;
    }
    if (!can_prove) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(exp_index);
      arith::ConstIntBound shape_bound = analyzer_->const_int_bound(exp_shape);
      if (index_bound->max_value < shape_bound->min_value) {
        can_prove = true;
      }
    }
    return can_prove;
  }

  bool CanProveLowerBound(const PrimExpr &index) {
    PrimExpr exp_index = ExpandBindings(index, local_bindings_);
    PrimExpr lower_cond = exp_index >= make_const(exp_index.dtype(), 0);
    bool can_prove = false;
    try {
      can_prove =
          analyzer_->CanProve(lower_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove = false;
    }
    if (!can_prove) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(exp_index);
      if (index_bound->min_value >= 0) {
        can_prove = true;
      }
    }
    return can_prove;
  }

  CachedAccessBounds CollectCachedAccessBounds(const BufferLoad &load,
                                               bool check_bounds) {
    CachedAccessBounds bounds;
    if (load->buffer.scope() != "global" ||
        load->indices.size() != load->buffer->shape.size()) {
      return bounds;
    }
    for (size_t i = 0; i < load->indices.size(); ++i) {
      PrimExpr index = load->indices[i];
      if (const auto *bcast = index.as<BroadcastNode>()) {
        index = bcast->value;
      }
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
          if (check_bounds) {
            PrimExpr base_i64 = cast(DataType::Int(64), ramp->base);
            PrimExpr last_elem_i64 =
                base_i64 + IntImm(DataType::Int(64), lanes_imm->value - 1);
            PrimExpr dim_i64 = cast(DataType::Int(64), shape_dim);
            bool low_ok = CanProveLowerBound(ramp->base);
            bool high_ok = CanProveUpperBound(last_elem_i64, dim_i64);
            if (!low_ok || !high_ok) {
              bounds.ramp_needs_guard = true;
              bounds.ramp_bounds_guarded = true;
              PrimExpr cond;
              if (!low_ok) {
                cond = (ramp->base >= make_const(ramp->base.dtype(), 0));
              }
              if (!high_ok) {
                PrimExpr upper = (last_elem_i64 < dim_i64);
                cond = cond.defined() ? tirx::And(cond, upper) : upper;
              }
              bounds.ramp_full_cond = analyzer_->Simplify(cond);
            }
          }
          continue;
        }
      }
      if (!check_bounds) {
        continue;
      }
      ICHECK(index.dtype().is_scalar())
          << "PPU cached memory bounds check does not support non-unit-stride "
             "vector index: "
          << index;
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

  void ApplyRampAlignmentGuard(const BufferLoad &load,
                               CachedAccessBounds *bounds) {
    if (!bounds->has_ramp || bounds->ramp_lanes <= 1 ||
        load->indices.size() != load->buffer->shape.size()) {
      return;
    }
    int64_t access_bytes =
        (load->buffer->dtype.bits() / 8) * bounds->ramp_lanes;
    PrimExpr raw_lin_off =
        analyzer_->Simplify(LinearOffsetWithElemOffsetInt64(load));
    PrimExpr expanded_lin = ExpandBindings(raw_lin_off, local_bindings_);
    if (!expanded_lin.same_as(raw_lin_off)) {
      auto exp_rem = ppu::TryComputePPUCachedVectorAlignRem(
          load->buffer, expanded_lin, access_bytes, analyzer_);
      if (exp_rem.has_value() && is_zero(*exp_rem)) {
        return;
      }
    }
    auto rem = ppu::TryComputePPUCachedVectorAlignRem(load->buffer, raw_lin_off,
                                                      access_bytes, analyzer_);
    if (!rem.has_value()) {
      bounds->ramp_needs_guard = true;
      bounds->ramp_full_cond = make_const(DataType::Bool(1), false);
      return;
    }
    if (is_zero(*rem)) {
      return;
    }
    bounds->ramp_needs_guard = true;
    PrimExpr align_cond =
        analyzer_->Simplify(EQ(*rem, IntImm(DataType::Int(64), 0)));
    bounds->ramp_full_cond =
        bounds->ramp_full_cond.defined()
            ? analyzer_->Simplify(tirx::And(bounds->ramp_full_cond, align_cond))
            : align_cond;
  }

  class IndexBufferLoadConditionCollector : public ExprVisitor {
  public:
    IndexBufferLoadConditionCollector(PPUCachedMemoryLegalizer *owner,
                                      Array<PrimExpr> *conds)
        : owner_(owner), conds_(conds) {}

    void VisitExpr_(const AndNode *op) final {
      VisitExpr(op->a);
      PrimExpr lhs = ExpandBindings(op->a, let_bindings_);
      PrimExpr prev = path_pred_;
      path_pred_ = prev.defined() ? tirx::And(prev, lhs) : lhs;
      VisitExpr(op->b);
      path_pred_ = prev;
    }

    void VisitExpr_(const OrNode *op) final {
      VisitExpr(op->a);
      PrimExpr not_lhs = tirx::Not(ExpandBindings(op->a, let_bindings_));
      PrimExpr prev = path_pred_;
      path_pred_ = prev.defined() ? tirx::And(prev, not_lhs) : not_lhs;
      VisitExpr(op->b);
      path_pred_ = prev;
    }

    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(builtin::if_then_else()) && op->args.size() == 3U) {
        VisitExpr(op->args[0]);
        PrimExpr cond = ExpandBindings(op->args[0], let_bindings_);
        PrimExpr prev = path_pred_;
        path_pred_ = prev.defined() ? tirx::And(prev, cond) : cond;
        VisitExpr(op->args[1]);
        PrimExpr not_cond = tirx::Not(cond);
        path_pred_ = prev.defined() ? tirx::And(prev, not_cond) : not_cond;
        VisitExpr(op->args[2]);
        path_pred_ = prev;
        return;
      }
      ExprVisitor::VisitExpr_(op);
    }

    void VisitExpr_(const LetNode *op) final {
      VisitExpr(op->value);
      ScopedLetBinding guard(&let_bindings_, op->var, op->value);
      VisitExpr(op->body);
    }

    void VisitExpr_(const BufferLoadNode *op) final {
      ExprVisitor::VisitExpr_(op);
      if (op->indices.size() != op->buffer->shape.size()) {
        return;
      }
      PrimExpr guard_pred = path_pred_;
      if (op->predicate.defined()) {
        PrimExpr bl_pred = ExpandBindings(op->predicate.value(), let_bindings_);
        guard_pred =
            guard_pred.defined() ? tirx::And(guard_pred, bl_pred) : bl_pred;
      }
      auto emit_guard = [&](const PrimExpr &raw_guard) {
        PrimExpr guarded = raw_guard;
        if (guard_pred.defined()) {
          guarded = owner_->analyzer_->Simplify(
              tirx::Or(tirx::Not(guard_pred), raw_guard));
        }
        if (!is_one(guarded) && !owner_->analyzer_->CanProve(guarded)) {
          conds_->push_back(guarded);
        }
      };
      for (size_t i = 0; i < op->indices.size(); ++i) {
        PrimExpr idx = ExpandBindings(op->indices[i], let_bindings_);
        if (const auto *bcast = idx.as<BroadcastNode>()) {
          idx = bcast->value;
        }
        if (!idx.dtype().is_scalar()) {
          continue;
        }
        PrimExpr dim = op->buffer->shape[i];
        if (!owner_->CanProveUpperBound(idx, dim)) {
          emit_guard(idx < dim);
        }
        if (!owner_->CanProveLowerBound(idx)) {
          emit_guard(idx >= make_const(idx.dtype(), 0));
        }
      }
    }

  private:
    PPUCachedMemoryLegalizer *owner_;
    Array<PrimExpr> *conds_;
    PrimExpr path_pred_;
    Map<Var, PrimExpr> let_bindings_;
  };

  void CollectIndexBufferLoadConditions(const PrimExpr &expr,
                                        Array<PrimExpr> *conds) {
    IndexBufferLoadConditionCollector collector(this, conds);
    collector(expr);
  }

  PrimExpr GetSafeValue(const Buffer &buffer) const {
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
    ICHECK(!raw_load->predicate.defined())
        << "PPU cached load intrinsic does not support predicated BufferLoad "
           "operands; use an explicit if guard instead.";
    ICHECK(ppu::IsSupportedPPUCachedElemDType(raw_load->buffer->dtype))
        << "PPU cached load intrinsic does not support sub-byte or bool "
           "element dtype, got "
        << raw_load->buffer->dtype;
    ICHECK(ppu::IsSupportedPPUCachedAccessBytes(op->dtype))
        << "PPU cached load intrinsic does not support vector dtype "
        << op->dtype;

    Array<PrimExpr> index_guard_conds;
    if (enable_safe_check_) {
      for (const PrimExpr &idx : raw_load->indices) {
        CollectIndexBufferLoadConditions(idx, &index_guard_conds);
      }
    }

    BufferLoad load = VisitBufferLoadIndices(raw_load);
    Call base_call(op->dtype, op->op, {load}, op->annotations, op->span);

    CachedAccessBounds bounds =
        CollectCachedAccessBounds(load, enable_safe_check_);
    ApplyRampAlignmentGuard(load, &bounds);
    if (!bounds.ramp_needs_guard && bounds.outer_conditions.empty() &&
        index_guard_conds.empty()) {
      return base_call;
    }

    PrimExpr safe_elem = GetSafeValue(load->buffer);
    if (!annotated_safe_value_by_data_.count(load->buffer->data) &&
        fallback_safe.defined()) {
      PrimExpr unwrapped_safe = fallback_safe.value();
      if (const auto *bcast = unwrapped_safe.as<BroadcastNode>()) {
        unwrapped_safe = bcast->value;
      }
      if (unwrapped_safe.dtype().is_scalar()) {
        safe_elem = unwrapped_safe;
      }
    }
    safe_elem =
        MakeSafeValueForDType(safe_elem, load->buffer->dtype, analyzer_);

    PrimExpr value = base_call;
    if (bounds.ramp_needs_guard) {
      auto [tail_base, tail_extent] = MakeTailRange(bounds);
      Call tail_call(op->dtype, op->op,
                     {load, tail_base, tail_extent, safe_elem}, op->annotations,
                     op->span);
      if (is_zero(bounds.ramp_full_cond)) {
        value = tail_call;
      } else {
        value = if_then_else(bounds.ramp_full_cond, value, tail_call);
      }
    }
    if (!bounds.outer_conditions.empty() || !index_guard_conds.empty()) {
      PrimExpr safe_vec =
          MakeSafeValueForDType(safe_elem, op->dtype, analyzer_);
      value = WrapExprWithGuards(value, bounds.outer_conditions,
                                 index_guard_conds, safe_vec);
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
      if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
        auto visit_expr = [this](const PrimExpr &expr) {
          return this->VisitExpr(expr);
        };
        Array<PrimExpr> args{
            detail::VisitAccessPtrBase(op->args[0], visit_expr),
            this->VisitExpr(op->args[1]),
            this->VisitExpr(op->args[2]),
        };
        if (args.same_as(op->args)) {
          return GetRef<PrimExpr>(op);
        }
        return Call(op->dtype, op->op, args, op->annotations, op->span);
      }
      if (op->op.same_as(builtin::address_of()) && op->args.size() == 1U) {
        if (const auto *bl = op->args[0].as<BufferLoadNode>()) {
          BufferLoad new_bl = VisitBufferLoadIndices(GetRef<BufferLoad>(bl));
          if (new_bl.same_as(op->args[0])) {
            return GetRef<PrimExpr>(op);
          }
          return Call(op->dtype, op->op, {new_bl}, op->annotations, op->span);
        }
      }
      if (IsValueReturningAtomicOp(GetRef<Op>(op_node)) &&
          reject_inline_atomics_) {
        ICHECK(false)
            << "PPU cached store does not support inline " << op_node->name
            << "; bind the atomic result to a local variable before passing it "
               "to tl_ppu.__st*.";
      }
      if (op->op.same_as(tl::__ldg()) && op->args.size() == 1U &&
          protect_raw_loads_) {
        UnwrappedLoad unwrapped = UnwrapSafeLoadArg(op->args[0]);
        if (unwrapped.load.defined()) {
          Array<PrimExpr> index_guard_conds;
          if (enable_safe_check_) {
            for (const PrimExpr &idx : unwrapped.load.value()->indices) {
              CollectIndexBufferLoadConditions(idx, &index_guard_conds);
            }
          }
          BufferLoad load = VisitBufferLoadIndices(unwrapped.load.value());
          Call ldg_call(op->dtype, op->op, {load}, op->annotations, op->span);
          if (!enable_safe_check_) {
            return ldg_call;
          }
          CachedAccessBounds bounds =
              CollectCachedAccessBounds(load, /*check_bounds=*/true);
          if (!bounds.ramp_needs_guard && bounds.outer_conditions.empty() &&
              index_guard_conds.empty()) {
            return ldg_call;
          }
          PrimExpr safe_val = MakeSafeValueForDType(GetSafeValue(load->buffer),
                                                    op->dtype, analyzer_);
          PrimExpr value = ldg_call;
          if (bounds.ramp_needs_guard) {
            value = if_then_else(bounds.ramp_full_cond, value, safe_val);
          }
          return WrapExprWithGuards(value, bounds.outer_conditions,
                                    index_guard_conds, safe_val);
        }
      }
    }
    return IRMutatorWithAnalyzer::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (IsGlobalBuffer(op->buffer)) {
      auto pol_it = active_load_policy_.find(op->buffer->data);
      if (pol_it != active_load_policy_.end() && !pol_it->second.empty()) {
        ICHECK(!op->buffer->dtype.is_bool() && !op->dtype.is_bool())
            << "Explicit PPU load_cache_policy \"" << pol_it->second
            << "\" is not supported for bool global loads.";
      }
    }
    Array<PrimExpr> index_guard_conds;
    if (protect_raw_loads_ && op->buffer.scope() == "global" &&
        enable_safe_check_) {
      for (const PrimExpr &idx : op->indices) {
        CollectIndexBufferLoadConditions(idx, &index_guard_conds);
      }
    }
    BufferLoad load =
        Downcast<BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));
    if (!protect_raw_loads_ || load->buffer.scope() != "global") {
      return load;
    }
    CachedAccessBounds bounds =
        CollectCachedAccessBounds(load, enable_safe_check_);
    ApplyRampAlignmentGuard(load, &bounds);
    if (!bounds.ramp_needs_guard && bounds.outer_conditions.empty() &&
        index_guard_conds.empty()) {
      return load;
    }
    PrimExpr safe_elem = MakeSafeValueForDType(GetSafeValue(load->buffer),
                                               load->buffer->dtype, analyzer_);

    PrimExpr value = load;
    if (bounds.ramp_needs_guard) {
      ICHECK(!load->predicate.defined())
          << "PPU cached store value does not support predicated raw global "
             "vector BufferLoad operands requiring tail/alignment "
             "legalization; use an explicit if guard instead.";
      ICHECK(ppu::IsSupportedPPUCachedElemDType(load->buffer->dtype) &&
             ppu::IsSupportedPPUCachedAccessBytes(load->dtype))
          << "PPU cached store value contains an unguarded or unaligned raw "
             "global vector load with unsupported tail dtype "
          << load->dtype << " (element dtype " << load->buffer->dtype
          << "); use a supported vector width or explicit per-lane load.";
      Op tail_op = ppu::__ldca();
      Map<String, ObjectRef> tail_ann;
      auto pol_it = active_load_policy_.find(load->buffer->data);
      if (pol_it != active_load_policy_.end() && !pol_it->second.empty()) {
        const std::string &pol = pol_it->second;
        if (pol == "cr") {
          tail_op = ppu::__ldg();
        } else if (pol == "cv") {
          tail_op = ppu::__ldcv();
        } else if (pol == "cg") {
          tail_op = ppu::__ldcg();
        } else if (pol == "cs") {
          tail_op = ppu::__ldcs();
        } else if (pol != "ca") {
          tail_ann.Set(ppu::kLoadCachePolicyAttr, StringImm(pol));
        }
      }
      auto [tail_base, tail_extent] = MakeTailRange(bounds);
      Call tail_call(load->dtype, tail_op,
                     {load, tail_base, tail_extent, safe_elem}, tail_ann,
                     load->span);
      if (is_zero(bounds.ramp_full_cond)) {
        value = tail_call;
      } else {
        value = if_then_else(bounds.ramp_full_cond, value, tail_call);
      }
    }
    if (!bounds.outer_conditions.empty() || !index_guard_conds.empty()) {
      PrimExpr safe_vec =
          MakeSafeValueForDType(safe_elem, load->dtype, analyzer_);
      value = WrapExprWithGuards(value, bounds.outer_conditions,
                                 index_guard_conds, safe_vec);
    }
    return value;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (IsGlobalBuffer(op->buffer)) {
      auto pol_it = active_store_policy_.find(op->buffer->data);
      if (pol_it != active_store_policy_.end() && !pol_it->second.empty()) {
        ICHECK(!op->buffer->dtype.is_bool() && !op->value.dtype().is_bool())
            << "Explicit PPU store_cache_policy \"" << pol_it->second
            << "\" is not supported for bool global stores.";
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt WrapWithConditions(const Stmt &stmt,
                          const Array<PrimExpr> &conditions) const {
    Stmt out = stmt;
    for (int i = static_cast<int>(conditions.size()) - 1; i >= 0; --i) {
      out = IfThenElse(conditions[i], out);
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
    bool prev_reject_atomics = reject_inline_atomics_;
    protect_raw_loads_ = true;
    reject_inline_atomics_ = true;
    PrimExpr new_val = this->VisitExpr(call->args[1]);
    protect_raw_loads_ = prev_protect;

    Optional<BufferLoad> dst_load;
    PrimExpr lowered_ptr;
    PrimExpr tail_base_ptr;
    PrimExpr dst_flat_offset;
    Array<PrimExpr> index_guard_conds;

    if (const auto *ptr_call = ptr_arg.as<CallNode>()) {
      if (ptr_call->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(ptr_call->args.size(), 3U)
            << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
        if (enable_safe_check_) {
          if (const auto *raw_bl = ptr_call->args[0].as<BufferLoadNode>()) {
            for (const PrimExpr &idx : raw_bl->indices) {
              CollectIndexBufferLoadConditions(idx, &index_guard_conds);
            }
          }
        }
        auto visit_expr = [this](const PrimExpr &expr) {
          return this->VisitExpr(expr);
        };
        BufferLoad base_load =
            detail::VisitAccessPtrBase(ptr_call->args[0], visit_expr);
        ICHECK(!base_load->predicate.defined())
            << "PPU cached store intrinsic does not support predicated "
               "BufferLoad destinations; use an explicit if guard instead.";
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
        tail_base_ptr = Call(DataType::Handle(), builtin::tvm_access_ptr(),
                             {tirx::TypeAnnotation(buf->dtype), buf->data,
                              IntImm(offset.dtype(), 0), extent, rw_mask});
        dst_flat_offset =
            analyzer_->Simplify(LinearOffsetWithElemOffsetInt64(base_load));
        dst_load = base_load;
      } else if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        ICHECK(false) << "PPU cached store intrinsic does not support raw "
                         "tvm_access_ptr destinations; pass a BufferRegion or "
                         "tl.access_ptr instead.";
      }
    }

    if (!lowered_ptr.defined()) {
      lowered_ptr = this->VisitExpr(ptr_arg);
    }
    reject_inline_atomics_ = prev_reject_atomics;

    Call full_call(call->dtype, call->op, {lowered_ptr, new_val},
                   call->annotations, call->span);
    Stmt store_stmt = Evaluate(full_call);

    if (dst_load.defined()) {
      CachedAccessBounds bounds =
          CollectCachedAccessBounds(dst_load.value(), enable_safe_check_);
      ApplyRampAlignmentGuard(dst_load.value(), &bounds);
      if (bounds.ramp_needs_guard) {
        DataType dst_elem_dtype = dst_load.value()->buffer->dtype;
        int64_t val_bits = static_cast<int64_t>(new_val.dtype().bits()) *
                           new_val.dtype().lanes();
        int64_t dst_elem_bits = dst_elem_dtype.bits();
        int64_t dst_elem_bytes = dst_elem_bits / 8;
        bool dst_elem_supported =
            ppu::IsSupportedPPUCachedElemDType(dst_elem_dtype) &&
            (dst_elem_bytes == 1 || dst_elem_bytes == 2 ||
             dst_elem_bytes == 4 || dst_elem_bytes == 8 ||
             dst_elem_bytes == 16);
        ICHECK(dst_elem_supported &&
               val_bits == bounds.ramp_lanes * dst_elem_bits)
            << "PPU cached vector store tail legalization requires "
               "byte-aligned destination elements matching the stored vector "
               "width; got dst_elem="
            << dst_elem_dtype << ", ramp_lanes=" << bounds.ramp_lanes
            << ", val_dtype=" << new_val.dtype();
        auto [tail_base, tail_extent] = MakeTailRange(bounds);
        Call tail_call(full_call->dtype, full_call->op,
                       {tail_base_ptr, new_val, dst_flat_offset, tail_base,
                        tail_extent, tirx::TypeAnnotation(dst_elem_dtype)},
                       full_call->annotations, full_call->span);
        if (is_zero(bounds.ramp_full_cond)) {
          store_stmt = Evaluate(tail_call);
        } else {
          store_stmt = IfThenElse(bounds.ramp_full_cond, store_stmt,
                                  Evaluate(tail_call));
        }
      }
      if (!bounds.outer_conditions.empty()) {
        store_stmt = WrapWithConditions(store_stmt, bounds.outer_conditions);
      }
    }
    if (!index_guard_conds.empty()) {
      store_stmt = WrapWithConditions(store_stmt, index_guard_conds);
    }
    return store_stmt;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    ScopedBindingsRestore guard(&local_bindings_);
    if (op->annotations.count(attr::kSafeValueMap)) {
      auto map = op->annotations.Get(attr::kSafeValueMap)
                     ->as<Map<Var, PrimExpr>>()
                     .value();
      for (const auto &[var, safe_value] : map) {
        annotated_safe_value_by_data_.Set(var, safe_value);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  bool enable_safe_check_{true};
  bool protect_raw_loads_{false};
  bool reject_inline_atomics_{false};
  Map<Var, PrimExpr> annotated_safe_value_by_data_;
};

class CachedLoadVectorizeChecker : public StmtExprVisitor {
public:
  CachedLoadVectorizeChecker(const Var &loop_var, int64_t lanes,
                             arith::Analyzer *analyzer,
                             Map<Var, PrimExpr> outer_bindings = {},
                             VarPolicyMap active_load_policy = {},
                             VarPolicyMap active_store_policy = {})
      : loop_var_(loop_var), lanes_(lanes), analyzer_(analyzer),
        local_bindings_(std::move(outer_bindings)),
        active_load_policy_(std::move(active_load_policy)),
        active_store_policy_(std::move(active_store_policy)) {}

  bool CanVectorize(const Stmt &body) {
    VisitStmt(body);
    return can_vectorize_ &&
           !(has_cached_load_ &&
             (has_disallowed_side_effect_ || has_loop_varying_cond_));
  }

private:
  bool CanProveAlignedForWidth(const Buffer &buf,
                               const PrimExpr &idx_at_0) const {
    int64_t access_bytes = (buf->dtype.bits() / 8) * lanes_;
    return ppu::CanProvePPUCachedVectorAligned(buf, idx_at_0, access_bytes,
                                               analyzer_);
  }

  void CheckScopedGlobalAccess(const Buffer &buf, const PrimExpr &raw_idx,
                               DataType access_dtype,
                               const VarPolicyMap &policy_map) {
    if (!IsGlobalBuffer(buf) ||
        !ppu::IsSupportedPPUCachedElemDType(buf->dtype)) {
      return;
    }
    auto it = policy_map.find(buf->data);
    if (it == policy_map.end() || it->second.empty()) {
      return;
    }
    PrimExpr idx = ExpandBindings(raw_idx, local_bindings_);
    if (!UsesVar(idx,
                 [this](const VarNode *v) { return v == loop_var_.get(); })) {
      return;
    }
    if (!idx.dtype().is_scalar() || !access_dtype.is_scalar()) {
      can_vectorize_ = false;
      return;
    }
    auto idx_base = ExtractUnitStrideBase(idx, loop_var_, analyzer_);
    if (!idx_base.has_value()) {
      return;
    }
    DataType vec_dtype = access_dtype.with_lanes(static_cast<int>(lanes_));
    if (!ppu::IsSupportedPPUCachedAccessBytes(vec_dtype) ||
        !CanProveAlignedForWidth(buf, *idx_base)) {
      can_vectorize_ = false;
    }
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    ScopedPolicyUpdate load_guard(&active_load_policy_, op,
                                  ppu::kAttrLoadCachePolicy);
    ScopedPolicyUpdate store_guard(&active_store_policy_, op,
                                   ppu::kAttrStoreCachePolicy);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BindNode *op) final {
    VisitExpr(op->value);
    if (!can_vectorize_) {
      return;
    }
    local_bindings_.Set(op->var, ExpandBindings(op->value, local_bindings_));
  }

  void VisitExpr_(const LetNode *op) final {
    VisitExpr(op->value);
    if (!can_vectorize_) {
      return;
    }
    ScopedLetBinding guard(&local_bindings_, op->var, op->value);
    VisitExpr(op->body);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    if (op->indices.size() == 1U) {
      CheckScopedGlobalAccess(op->buffer, op->indices[0], op->dtype,
                              active_load_policy_);
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    if (op->indices.size() == 1U) {
      CheckScopedGlobalAccess(op->buffer, op->indices[0], op->buffer->dtype,
                              active_store_policy_);
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    PrimExpr cond = ExpandBindings(op->condition, local_bindings_);
    if (UsesVar(cond,
                [this](const VarNode *v) { return v == loop_var_.get(); })) {
      has_loop_varying_cond_ = true;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (!can_vectorize_) {
      return;
    }
    if (op->op.same_as(builtin::if_then_else()) && op->args.size() == 3U) {
      PrimExpr cond = ExpandBindings(op->args[0], local_bindings_);
      if (UsesVar(cond,
                  [this](const VarNode *v) { return v == loop_var_.get(); })) {
        has_loop_varying_cond_ = true;
      }
    }
    if (const auto *op_node = op->op.as<OpNode>()) {
      if (ppu::IsPPUCachedStoreOp(GetRef<Op>(op_node))) {
        // Explicit cached stores are not vectorizable by the shared
        // VectorizeLoop pass (which would substitute lane 0 into a
        // loop-varying destination pointer when the value is invariant).
        can_vectorize_ = false;
        return;
      }
      if (ppu::IsPPUCachedLoadOp(GetRef<Op>(op_node))) {
        has_cached_load_ = true;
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
        PrimExpr idx = ExpandBindings(bl->indices[0], local_bindings_);
        if (!UsesVar(idx, [this](const VarNode *v) {
              return v == loop_var_.get();
            })) {
          // Loop-invariant scalar cached load stays scalar during
          // VectorizeLoop and broadcasts cleanly.
          StmtExprVisitor::VisitExpr_(op);
          return;
        }
        auto idx_base = ExtractUnitStrideBase(idx, loop_var_, analyzer_);
        if (!idx_base.has_value()) {
          can_vectorize_ = false;
          return;
        }
        DataType vec_dtype = op->dtype.with_lanes(static_cast<int>(lanes_));
        if (!ppu::IsSupportedPPUCachedAccessBytes(vec_dtype)) {
          can_vectorize_ = false;
          return;
        }
        if (!CanProveAlignedForWidth(bl->buffer, *idx_base)) {
          can_vectorize_ = false;
          return;
        }
      }
    }
    if (IsDisallowedSideEffectCall(op)) {
      has_disallowed_side_effect_ = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  Var loop_var_;
  int64_t lanes_;
  arith::Analyzer *analyzer_;
  Map<Var, PrimExpr> local_bindings_;
  VarPolicyMap active_load_policy_;
  VarPolicyMap active_store_policy_;
  bool can_vectorize_{true};
  bool has_cached_load_{false};
  bool has_disallowed_side_effect_{false};
  bool has_loop_varying_cond_{false};
};

// Strip loop-varying monotonic bounds guards around tl.ppu.__ld* calls into a
// loop-invariant full-tile fast path so full tiles of unaligned T.Parallel
// kernels (e.g. N=301) still widen to full-width vector cached loads.
class GuardedCachedLoopFastPathExtractor : public StmtExprMutator {
public:
  GuardedCachedLoopFastPathExtractor(const Var &loop_var, int64_t lanes,
                                     arith::Analyzer *analyzer)
      : loop_var_(loop_var), lanes_(lanes), analyzer_(analyzer) {}

  struct Result {
    bool valid{false};
    bool stripped_any{false};
    PrimExpr full_cond;
    Stmt fast_body;
  };

  Result Extract(const Stmt &body) {
    bool has_cached_load = false;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>()) {
        if (const auto *op_node = call->op.as<OpNode>()) {
          if (ppu::IsPPUCachedLoadOp(GetRef<Op>(op_node))) {
            has_cached_load = true;
          }
        }
      }
    });
    if (!has_cached_load) {
      return {};
    }
    Stmt fast_body = VisitStmt(body);
    if (!valid_ || !stripped_any_ || !full_cond_.defined()) {
      return {};
    }
    return {true, true, analyzer_->Simplify(full_cond_), fast_body};
  }

private:
  bool DependsOnLoopVar(const PrimExpr &expr) const {
    return UsesVar(expr,
                   [this](const VarNode *v) { return v == loop_var_.get(); });
  }

  bool StrengthenCondition(const PrimExpr &cond, PrimExpr *out_cond) const {
    PrimExpr expanded = ExpandBindings(cond, local_bindings_);
    if (!DependsOnLoopVar(expanded)) {
      *out_cond = expanded;
      return true;
    }
    if (const auto *and_node = expanded.as<AndNode>()) {
      PrimExpr a, b;
      if (!StrengthenCondition(and_node->a, &a) ||
          !StrengthenCondition(and_node->b, &b)) {
        return false;
      }
      *out_cond = tirx::And(a, b);
      return true;
    }
    auto make_last = [&](const PrimExpr &base) {
      return base + make_const(base.dtype(), lanes_ - 1);
    };
    auto try_cmp = [&](const PrimExpr &lhs, const PrimExpr &rhs,
                       bool upper_on_lhs, auto make_op) -> bool {
      if (auto base = ExtractUnitStrideBase(
              ExpandBindings(lhs, local_bindings_), loop_var_, analyzer_);
          base.has_value() && !DependsOnLoopVar(rhs)) {
        *out_cond = make_op(upper_on_lhs ? make_last(*base) : *base, rhs);
        return true;
      }
      if (auto base = ExtractUnitStrideBase(
              ExpandBindings(rhs, local_bindings_), loop_var_, analyzer_);
          base.has_value() && !DependsOnLoopVar(lhs)) {
        *out_cond = make_op(lhs, upper_on_lhs ? *base : make_last(*base));
        return true;
      }
      return false;
    };
    if (const auto *lt = expanded.as<LTNode>()) {
      return try_cmp(lt->a, lt->b, true,
                     [](PrimExpr a, PrimExpr b) { return a < b; });
    }
    if (const auto *le = expanded.as<LENode>()) {
      return try_cmp(le->a, le->b, true,
                     [](PrimExpr a, PrimExpr b) { return a <= b; });
    }
    if (const auto *ge = expanded.as<GENode>()) {
      return try_cmp(ge->a, ge->b, false,
                     [](PrimExpr a, PrimExpr b) { return a >= b; });
    }
    if (const auto *gt = expanded.as<GTNode>()) {
      return try_cmp(gt->a, gt->b, false,
                     [](PrimExpr a, PrimExpr b) { return a > b; });
    }
    return false;
  }

  bool IsSafeHoistableExpr(const PrimExpr &expr) const {
    bool safe = true;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (!safe) {
        return;
      }
      if (node.as<BufferLoadNode>() != nullptr) {
        safe = false;
        return;
      }
      if (const auto *var = node.as<VarNode>()) {
        if (inner_defined_vars_.count(GetRef<Var>(var)) != 0) {
          safe = false;
          return;
        }
      }
      if (const auto *call = node.as<CallNode>()) {
        if (SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure) {
          safe = false;
        }
      }
    });
    return safe;
  }

  void AddFullCond(const PrimExpr &cond) {
    if (!IsSafeHoistableExpr(cond)) {
      valid_ = false;
      return;
    }
    full_cond_ = full_cond_.defined() ? tirx::And(full_cond_, cond) : cond;
  }

  Stmt VisitStmt_(const BindNode *op) final {
    PrimExpr val = VisitExpr(op->value);
    inner_defined_vars_.insert(op->var);
    local_bindings_.Set(op->var, ExpandBindings(val, local_bindings_));
    if (val.same_as(op->value)) {
      return GetRef<Stmt>(op);
    }
    return Bind(op->var, val, op->span);
  }

  PrimExpr VisitExpr_(const LetNode *op) final {
    PrimExpr val = VisitExpr(op->value);
    bool had_inner = inner_defined_vars_.count(op->var) != 0;
    inner_defined_vars_.insert(op->var);
    PrimExpr body;
    {
      ScopedLetBinding guard(&local_bindings_, op->var, val);
      body = VisitExpr(op->body);
    }
    if (!had_inner) {
      inner_defined_vars_.erase(op->var);
    }
    if (val.same_as(op->value) && body.same_as(op->body)) {
      return GetRef<PrimExpr>(op);
    }
    return Let(op->var, val, body, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    // Do not hoist conditions out of nested loops whose loop variables are
    // not in scope at the outer vectorized loop entry.
    valid_ = false;
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    valid_ = false;
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    bool index_depends_on_loop = false;
    for (const PrimExpr &idx : op->indices) {
      if (DependsOnLoopVar(ExpandBindings(idx, local_bindings_))) {
        index_depends_on_loop = true;
        break;
      }
    }
    if (!index_depends_on_loop) {
      valid_ = false;
      return GetRef<Stmt>(op);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::if_then_else()) && op->args.size() == 3U) {
      if (DependsOnLoopVar(ExpandBindings(op->args[0], local_bindings_))) {
        PrimExpr strengthened;
        if (!StrengthenCondition(op->args[0], &strengthened)) {
          valid_ = false;
          return GetRef<PrimExpr>(op);
        }
        AddFullCond(strengthened);
        stripped_any_ = true;
        return VisitExpr(op->args[1]);
      }
      // Do not hoist loop-varying guards out of an invariant if_then_else
      // branch; also reject if any subexpression carries side effects or an
      // inner loop-varying if_then_else guard that VectorizeLoop would
      // partially scalarize.
      bool invalid_nested = false;
      PostOrderVisit(GetRef<PrimExpr>(op), [&](const ObjectRef &node) {
        if (!invalid_nested) {
          if (const auto *call = node.as<CallNode>()) {
            if (IsDisallowedSideEffectCall(call)) {
              invalid_nested = true;
            } else if (call != op &&
                       call->op.same_as(builtin::if_then_else()) &&
                       call->args.size() == 3U &&
                       DependsOnLoopVar(
                           ExpandBindings(call->args[0], local_bindings_))) {
              invalid_nested = true;
            }
          }
        }
      });
      if (invalid_nested) {
        valid_ = false;
      }
      return GetRef<PrimExpr>(op);
    }
    if (IsDisallowedSideEffectCall(op)) {
      valid_ = false;
      return GetRef<PrimExpr>(op);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    if (DependsOnLoopVar(ExpandBindings(op->condition, local_bindings_))) {
      if (op->else_case.defined()) {
        valid_ = false;
        return GetRef<Stmt>(op);
      }
      PrimExpr strengthened;
      if (!StrengthenCondition(op->condition, &strengthened)) {
        valid_ = false;
        return GetRef<Stmt>(op);
      }
      AddFullCond(strengthened);
      stripped_any_ = true;
      return VisitStmt(op->then_case);
    }
    // Conservatively decline extraction across loop-invariant branches so
    // guarded expressions inside them are never hoisted outside their guard.
    valid_ = false;
    return GetRef<Stmt>(op);
  }

  Var loop_var_;
  int64_t lanes_;
  arith::Analyzer *analyzer_;
  Map<Var, PrimExpr> local_bindings_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> inner_defined_vars_;
  bool valid_{true};
  bool stripped_any_{false};
  PrimExpr full_cond_;
};

class PPUCachedVectorizedLoopSanitizer : public PPUCachedMutatorBase {
public:
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;
    PPUCachedVectorizedLoopSanitizer sanitizer(&analyzer);
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = sanitizer.VisitStmt(f->body);
    if (sanitizer.split_any_) {
      fptr->body = tirx::ConvertSSA(std::move(fptr->body));
    }
    return f;
  }

private:
  using PPUCachedMutatorBase::PPUCachedMutatorBase;

  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(PPUCachedMutatorBase::VisitStmt_(op));
    if (loop->kind != ForKind::kVectorized || !is_zero(loop->min)) {
      return loop;
    }
    const auto *extent_imm = loop->extent.as<IntImmNode>();
    if (extent_imm == nullptr || extent_imm->value <= 1) {
      return loop;
    }
    int64_t lanes = extent_imm->value;
    GuardedCachedLoopFastPathExtractor extractor(loop->loop_var, lanes,
                                                 analyzer_);
    auto split = extractor.Extract(loop->body);
    if (split.valid && split.stripped_any) {
      CachedLoadVectorizeChecker fast_checker(
          loop->loop_var, lanes, analyzer_, local_bindings_,
          active_load_policy_, active_store_policy_);
      if (fast_checker.CanVectorize(split.fast_body)) {
        For fast_loop = loop;
        fast_loop.CopyOnWrite()->body = split.fast_body;
        if (is_one(split.full_cond)) {
          return fast_loop;
        }
        For tail_loop = loop;
        tail_loop.CopyOnWrite()->kind = ForKind::kSerial;
        if (is_zero(split.full_cond)) {
          return tail_loop;
        }
        split_any_ = true;
        return IfThenElse(split.full_cond, fast_loop, tail_loop);
      }
    }
    CachedLoadVectorizeChecker checker(loop->loop_var, lanes, analyzer_,
                                       local_bindings_, active_load_policy_,
                                       active_store_policy_);
    if (!checker.CanVectorize(loop->body)) {
      loop.CopyOnWrite()->kind = ForKind::kSerial;
    }
    return loop;
  }

  bool split_any_{false};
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
    if (ctx->GetConfig<Bool>("tirx.disable_vectorize", Bool(false)).value()) {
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
