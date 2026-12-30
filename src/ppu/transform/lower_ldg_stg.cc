/*!
 * \file lower_ldg_stg.cc
 * \brief Lower Ramp-based global memory load/store to ldg/stg intrinsics
 *
 * This pass transforms vectorized global memory loads and stores (using Ramp
 * indices) into explicit ldg32/64/128/256 and stg32/64/128/256 intrinsics for
 * better codegen.
 *
 * Key behaviors:
 * 1. Converts Ramp-based global BufferLoad to ldg intrinsics
 * 2. Converts Ramp-based global BufferStore to stg intrinsics
 * 3. Supports predicated loads (if_then_else with else=0)
 * 4. Supports predicated stores (if_then_else with empty then case)
 *
 * Pass configurations:
 * - tl.enable_lower_ldgstg: Enable non-predicated ldg/stg lowering (default:
 * OFF)
 * - tl.enable_lower_ldgstg_predicated: Enable predicated ldg/stg lowering
 * (default: OFF)
 */

#include "support/check.h"
#include <tvm/arith/analyzer.h>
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
#include "tir/ir/buffer_common.h"

#include <string>
#include <unordered_map>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class LowerLDGSTGRewriter : public arith::IRMutatorWithAnalyzer {
public:
  explicit LowerLDGSTGRewriter(arith::Analyzer *analyzer,
                               bool enable_non_predicated,
                               bool enable_predicated)
      : IRMutatorWithAnalyzer(analyzer),
        enable_non_predicated_(enable_non_predicated),
        enable_predicated_(enable_predicated) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == ppu::kAttrLoadCachePolicy ||
        op->attr_key == ppu::kAttrStoreCachePolicy) {
      auto var_opt = op->node.as<Var>();
      const auto *str = op->value.as<StringImmNode>();
      if (var_opt.has_value() && str != nullptr) {
        Var var = var_opt.value();
        auto &map = (op->attr_key == ppu::kAttrLoadCachePolicy)
                        ? load_cache_policy_
                        : store_cache_policy_;
        auto prev_it = map.find(var);
        bool had_prev = (prev_it != map.end());
        std::string prev_val = had_prev ? prev_it->second : "";
        map[var] = str->value;
        Stmt body = this->VisitStmt(op->body);
        if (had_prev) {
          map[var] = prev_val;
        } else {
          map.erase(var);
        }
        if (body.same_as(op->body)) {
          return GetRef<Stmt>(op);
        }
        return AttrStmt(op->node, op->attr_key, op->value, body, op->span);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const BufferStoreNode *store) final {
    // Skip if non-predicated lowering is disabled
    if (!enable_non_predicated_) {
      return IRMutatorWithAnalyzer::VisitStmt_(store);
    }

    // Only handle unpredicated global memory stores
    if (store->buffer.scope() != "global" || store->predicate.defined()) {
      return IRMutatorWithAnalyzer::VisitStmt_(store);
    }

    // Assume buffer has been flattened by FlattenBuffer pass
    ICHECK(store->indices.size() == 1)
        << "Expected flattened buffer with single index, but got "
        << store->indices.size() << " indices for buffer "
        << store->buffer->name;

    // Check if this is a Ramp-based store (vectorized)
    if (store->indices[0]->IsInstance<RampNode>()) {
      auto ramp = store->indices[0].as<RampNode>();
      // Check if stride is 1 (contiguous access)
      if (auto stride_imm = ramp->stride.as<IntImmNode>()) {
        if (stride_imm->value == 1) {
          // Get lanes from the index dtype
          int lanes = store->indices[0]->dtype.lanes();
          // Use bits() to correctly handle sub-byte types like float4_e2m1fn
          int total_bits = lanes * store->buffer->dtype.bits();

          // Check for supported vector widths (32/64/128/256 bits)
          if ((total_bits == 32 || total_bits == 64 || total_bits == 128 ||
               total_bits == 256) &&
              IsAlignedForActivePolicy(store->buffer, ramp->base, total_bits,
                                       store_cache_policy_)) {
            return LowerToSTG(store, ramp->base, total_bits);
          }
        }
      }
    } else {
      // Single element store (non-Ramp)
      int bits = store->buffer->dtype.bits();
      if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
        return LowerToSTG(store, store->indices[0], bits);
      }
    }

    // Check if store value is an if_then_else with empty then case (predicated
    // store) This pattern appears as: if (pred) { store } which gets lowered to
    // BufferStore with if_then_else in the IfThenElse statement handling
    return IRMutatorWithAnalyzer::VisitStmt_(store);
  }

  Stmt VisitStmt_(const IfThenElseNode *if_stmt) final {
    // Skip if predicated lowering is disabled
    if (!enable_predicated_) {
      return IRMutatorWithAnalyzer::VisitStmt_(if_stmt);
    }

    // Check for predicated store pattern:
    // if (pred) { } else { BufferStore(...) }
    // This represents a store that only happens when pred is false
    // We convert this to stg with predicate = !pred

    // Actually, the more common pattern for predicated store is:
    // if (pred) { BufferStore(...) }
    // which means store only when pred is true
    if (!if_stmt->else_case.defined()) {
      // Check if then_case is a single BufferStore to global memory with Ramp
      if (auto seq = if_stmt->then_case.as<SeqStmtNode>()) {
        // Multiple statements, not a simple predicated store
        return IRMutatorWithAnalyzer::VisitStmt_(if_stmt);
      }

      if (auto store = if_stmt->then_case.as<BufferStoreNode>()) {
        // Only handle unpredicated global memory stores
        if (IsGlobalBuffer(store->buffer) && !store->predicate.defined()) {
          // Do not duplicate a non-pure predicate across nested predicated
          // loads and the predicated store (e.g. atomic_add(...) == 0 or
          // memory loads).
          if (SideEffect(if_stmt->condition) > CallEffectKind::kPure) {
            return IRMutatorWithAnalyzer::VisitStmt_(if_stmt);
          }
          // Lowering `if (pred) { store(value); }` to
          // `store_conditional(value, pred)` evaluates `value` before the
          // predicate is applied by the intrinsic. This is only safe when the
          // value can be evaluated unconditionally. Global loads are handled by
          // this pass using predicated ldg intrinsics below; shared/local loads
          // do not have an equivalent guard here and must remain inside the
          // explicit IfThenElse.
          if (!CanEvaluateStoreOutsidePredicate(store)) {
            return IRMutatorWithAnalyzer::VisitStmt_(if_stmt);
          }

          // Assume buffer has been flattened by FlattenBuffer pass
          ICHECK(store->indices.size() == 1)
              << "Expected flattened buffer with single index, but got "
              << store->indices.size() << " indices for buffer "
              << store->buffer->name;

          // Check if this is a Ramp-based store (vectorized)
          if (store->indices[0]->IsInstance<RampNode>()) {
            auto ramp = store->indices[0].as<RampNode>();
            // Check if stride is 1 (contiguous access)
            if (auto stride_imm = ramp->stride.as<IntImmNode>()) {
              if (stride_imm->value == 1) {
                // Get lanes from the index dtype
                int lanes = store->indices[0]->dtype.lanes();
                // Use bits() to correctly handle sub-byte types like
                // float4_e2m1fn
                int total_bits = lanes * store->buffer->dtype.bits();

                // Check for supported vector widths (32/64/128/256 bits)
                if ((total_bits == 32 || total_bits == 64 ||
                     total_bits == 128 || total_bits == 256) &&
                    IsAlignedForActivePolicy(store->buffer, ramp->base,
                                             total_bits, store_cache_policy_)) {
                  PrimExpr visited_cond = this->VisitExpr(if_stmt->condition);
                  return LowerToSTGPredicated(store, ramp->base, total_bits,
                                              visited_cond);
                }
              }
            }
          } else {
            // Single element predicated store (non-Ramp)
            int bits = store->buffer->dtype.bits();
            if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
              PrimExpr visited_cond = this->VisitExpr(if_stmt->condition);
              return LowerToSTGPredicated(store, store->indices[0], bits,
                                          visited_cond);
            }
          }
        }
      }
    }

    return IRMutatorWithAnalyzer::VisitStmt_(if_stmt);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *load) final {
    // Only handle unpredicated global memory loads
    if (load->buffer.scope() != "global" || load->predicate.defined()) {
      return IRMutatorWithAnalyzer::VisitExpr_(load);
    }

    // Check if we're in a predicated context (from IfThenElse store pattern)
    // In this case, we need to use predicated load regardless of
    // enable_non_predicated_
    bool use_predicated = current_predicate_.defined();

    // Skip if non-predicated lowering is disabled and we're not in predicated
    // context
    if (!enable_non_predicated_ && !use_predicated) {
      return IRMutatorWithAnalyzer::VisitExpr_(load);
    }

    // Assume buffer has been flattened by FlattenBuffer pass
    ICHECK(load->indices.size() == 1)
        << "Expected flattened buffer with single index, but got "
        << load->indices.size() << " indices for buffer " << load->buffer->name;

    // Check if this is a Ramp-based load (vectorized)
    if (load->indices[0]->IsInstance<RampNode>()) {
      auto ramp = load->indices[0].as<RampNode>();
      // Check if stride is 1 (contiguous access)
      if (auto stride_imm = ramp->stride.as<IntImmNode>()) {
        if (stride_imm->value == 1) {
          // Get lanes from the index dtype
          int lanes = load->indices[0]->dtype.lanes();
          // Use bits() to correctly handle sub-byte types like float4_e2m1fn
          int total_bits = lanes * load->buffer->dtype.bits();

          // Check for supported vector widths (32/64/128/256 bits)
          if ((total_bits == 32 || total_bits == 64 || total_bits == 128 ||
               total_bits == 256) &&
              IsAlignedForActivePolicy(load->buffer, ramp->base, total_bits,
                                       load_cache_policy_)) {
            if (use_predicated) {
              return LowerToLDGPredicated(load, ramp->base, total_bits,
                                          current_predicate_.value());
            }
            return LowerToLDG(load, ramp->base, total_bits);
          }
        }
      }
    } else {
      // Single element load (non-Ramp)
      int bits = load->buffer->dtype.bits();
      if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
        if (use_predicated) {
          return LowerToLDGPredicated(load, load->indices[0], bits,
                                      current_predicate_.value());
        }
        return LowerToLDG(load, load->indices[0], bits);
      }
    }

    return IRMutatorWithAnalyzer::VisitExpr_(load);
  }

  static bool IsExplicitCachedLoadOp(const Op &op) {
    return op.same_as(tl::__ldg()) || ppu::IsPPUCachedLoadOp(op);
  }

  PrimExpr VisitExpr_(const CallNode *call) final {
    // Explicit cached-load intrinsics take an address-bearing BufferLoad as
    // their first operand. Preserve that BufferLoad so VisitExpr_(BufferLoad)
    // does not rewrite it into a value-returning tl::ldg* call while still
    // visiting its index/predicate expressions and any extra tail operands.
    if (const auto *op_node = call->op.as<OpNode>()) {
      if (IsExplicitCachedLoadOp(GetRef<Op>(op_node)) && !call->args.empty()) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          auto load = GetRef<BufferLoad>(bl);
          Array<PrimExpr> new_indices = bl->indices.Map(
              [this](const PrimExpr &idx) { return this->VisitExpr(idx); });
          Optional<PrimExpr> new_pred = bl->predicate;
          if (bl->predicate.defined()) {
            new_pred = this->VisitExpr(bl->predicate.value());
          }
          bool changed = !new_indices.same_as(bl->indices) ||
                         !new_pred.same_as(bl->predicate);
          if (changed) {
            auto *writer = load.CopyOnWrite();
            writer->indices = std::move(new_indices);
            writer->predicate = std::move(new_pred);
          }
          Array<PrimExpr> new_args;
          new_args.reserve(call->args.size());
          new_args.push_back(load);
          for (size_t i = 1; i < call->args.size(); ++i) {
            PrimExpr arg = this->VisitExpr(call->args[i]);
            if (!arg.same_as(call->args[i])) {
              changed = true;
            }
            new_args.push_back(std::move(arg));
          }
          if (!changed) {
            return GetRef<PrimExpr>(call);
          }
          return Call(call->dtype, call->op, std::move(new_args),
                      call->annotations, call->span);
        }
      }
    }

    // Skip if predicated lowering is disabled
    if (!enable_predicated_) {
      return IRMutatorWithAnalyzer::VisitExpr_(call);
    }

    // Check for if_then_else pattern for predicated loads
    if (call->op.same_as(builtin::if_then_else()) && call->args.size() == 3) {
      PrimExpr condition = call->args[0];
      PrimExpr then_value = call->args[1];
      PrimExpr else_value = call->args[2];

      // Check if else value is zero (required for predicated ldg)
      bool else_is_zero = false;
      if (auto bcast = else_value.as<BroadcastNode>()) {
        if (auto f = bcast->value.as<FloatImmNode>()) {
          else_is_zero = (f->value == 0.0f);
        } else if (auto i = bcast->value.as<IntImmNode>()) {
          else_is_zero = (i->value == 0);
        }
      } else if (auto f = else_value.as<FloatImmNode>()) {
        else_is_zero = (f->value == 0.0f);
      } else if (auto i = else_value.as<IntImmNode>()) {
        else_is_zero = (i->value == 0);
      }

      if (else_is_zero) {
        // Preserve short-circuit control flow when the predicate is not pure
        // (e.g. atomic_add(...) == 0 or memory loads), since predicated load
        // lowering duplicates the predicate into both inner index loads and
        // the outer predicated load.
        if (SideEffect(condition) > CallEffectKind::kPure) {
          return IRMutatorWithAnalyzer::VisitExpr_(call);
        }
        // Check if then_value is a BufferLoad from global memory with Ramp
        if (auto load = then_value.as<BufferLoadNode>()) {
          if (IsGlobalBuffer(load->buffer) && !load->predicate.defined()) {
            // Assume buffer has been flattened by FlattenBuffer pass
            ICHECK(load->indices.size() == 1)
                << "Expected flattened buffer with single index, but got "
                << load->indices.size() << " indices for buffer "
                << load->buffer->name;

            if (load->indices[0]->IsInstance<RampNode>()) {
              auto ramp = load->indices[0].as<RampNode>();
              if (auto stride_imm = ramp->stride.as<IntImmNode>()) {
                if (stride_imm->value == 1) {
                  // Get lanes from the index dtype
                  int lanes = load->indices[0]->dtype.lanes();
                  // Use bits() to correctly handle sub-byte types like
                  // float4_e2m1fn
                  int total_bits = lanes * load->buffer->dtype.bits();

                  // Check for supported vector widths (32/64/128/256 bits)
                  if ((total_bits == 32 || total_bits == 64 ||
                       total_bits == 128 || total_bits == 256) &&
                      IsAlignedForActivePolicy(load->buffer, ramp->base,
                                               total_bits,
                                               load_cache_policy_) &&
                      !HasUnsafeUnconditionalExpr(
                          ramp->base, /*allow_predicated_ldg=*/true)) {
                    PrimExpr visited_cond = this->VisitExpr(condition);
                    PrimExpr effective_pred =
                        current_predicate_.defined()
                            ? tirx::And(current_predicate_.value(),
                                        visited_cond)
                            : visited_cond;
                    return LowerToLDGPredicated(load, ramp->base, total_bits,
                                                effective_pred);
                  }
                }
              }
            } else {
              // Single element predicated load (non-Ramp)
              int bits = load->buffer->dtype.bits();
              if ((bits == 32 || bits == 64 || bits == 128 || bits == 256) &&
                  !HasUnsafeUnconditionalExpr(load->indices[0],
                                              /*allow_predicated_ldg=*/true)) {
                PrimExpr visited_cond = this->VisitExpr(condition);
                PrimExpr effective_pred =
                    current_predicate_.defined()
                        ? tirx::And(current_predicate_.value(), visited_cond)
                        : visited_cond;
                return LowerToLDGPredicated(load, load->indices[0], bits,
                                            effective_pred);
              }
            }
          }
        }
      }
    }

    return IRMutatorWithAnalyzer::VisitExpr_(call);
  }

private:
  using VarPolicyMap =
      std::unordered_map<Var, std::string, ObjectPtrHash, ObjectPtrEqual>;
  bool enable_non_predicated_{false};
  bool enable_predicated_{true};
  ffi::Optional<PrimExpr>
      current_predicate_; // Track predicate context for nested loads
  VarPolicyMap load_cache_policy_;
  VarPolicyMap store_cache_policy_;

  Map<String, ObjectRef>
  MakeCachePolicyAnnotations(const Var &buffer_var,
                             const VarPolicyMap &policy_map) {
    Map<String, ObjectRef> ann;
    auto it = policy_map.find(buffer_var);
    if (it != policy_map.end() && !it->second.empty()) {
      ann.Set("cache_policy", StringImm(it->second));
    }
    return ann;
  }

  bool IsAlignedForActivePolicy(const Buffer &buffer, const PrimExpr &base,
                                int total_bits,
                                const VarPolicyMap &policy_map) const {
    auto it = policy_map.find(buffer->data);
    if (it == policy_map.end() || it->second.empty()) {
      return true;
    }
    if (!ppu::IsSupportedPPUCachedElemDType(buffer->dtype)) {
      return true;
    }
    return ppu::CanProvePPUCachedVectorAligned(buffer, base, total_bits / 8,
                                               this->analyzer_);
  }

  bool CanLowerLoadToPredicatedLDG(const BufferLoadNode *load) const {
    if (!IsGlobalBuffer(load->buffer) || load->indices.size() != 1U ||
        load->predicate.defined()) {
      return false;
    }
    int total_bits = 0;
    if (const auto *ramp = load->indices[0].as<RampNode>()) {
      const auto *stride_imm = ramp->stride.as<IntImmNode>();
      if (stride_imm == nullptr || stride_imm->value != 1) {
        return false;
      }
      total_bits = load->indices[0]->dtype.lanes() * load->buffer->dtype.bits();
      if (!IsAlignedForActivePolicy(load->buffer, ramp->base, total_bits,
                                    load_cache_policy_)) {
        return false;
      }
    } else {
      total_bits = load->buffer->dtype.bits();
    }
    return total_bits == 32 || total_bits == 64 || total_bits == 128 ||
           total_bits == 256;
  }

  bool HasUnsafeUnconditionalExpr(const PrimExpr &expr,
                                  bool allow_predicated_ldg) const {
    auto is_safe_div_or_mod = [](const PrimExpr &lhs, const PrimExpr &rhs) {
      if (lhs.dtype().is_float() || rhs.dtype().is_float()) {
        return true;
      }
      if (const auto *imm = rhs.as<IntImmNode>()) {
        return imm->value > 0;
      }
      return false;
    };
    bool unsafe = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (unsafe) {
        return;
      }
      if (const auto *div = node.as<DivNode>()) {
        if (!is_safe_div_or_mod(div->a, div->b)) {
          unsafe = true;
        }
        return;
      }
      if (const auto *mod = node.as<ModNode>()) {
        if (!is_safe_div_or_mod(mod->a, mod->b)) {
          unsafe = true;
        }
        return;
      }
      if (const auto *fdiv = node.as<FloorDivNode>()) {
        if (!is_safe_div_or_mod(fdiv->a, fdiv->b)) {
          unsafe = true;
        }
        return;
      }
      if (const auto *fmod = node.as<FloorModNode>()) {
        if (!is_safe_div_or_mod(fmod->a, fmod->b)) {
          unsafe = true;
        }
        return;
      }
      if (const auto *call = node.as<CallNode>()) {
        if (const auto *op_node = call->op.as<OpNode>()) {
          Op op = GetRef<Op>(op_node);
          if (IsExplicitCachedLoadOp(op)) {
            unsafe = true;
            return;
          }
          if (!op.same_as(builtin::if_then_else()) &&
              SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure) {
            unsafe = true;
            return;
          }
        } else if (SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure) {
          unsafe = true;
          return;
        }
      }
      if (const auto *load = node.as<BufferLoadNode>()) {
        if (!allow_predicated_ldg || !CanLowerLoadToPredicatedLDG(load)) {
          unsafe = true;
        }
      }
    });
    return unsafe;
  }

  bool CanEvaluateStoreOutsidePredicate(const BufferStoreNode *store) {
    // Lowering `if (pred) { Y[idx] = value; }` to `stg_conditional(Y, value,
    // pred)` evaluates both `idx` and `value` unconditionally before applying
    // `pred`. Keep the original `IfThenElse` whenever `idx` contains any load,
    // div/mod, or side effect, or whenever `value` contains an explicit cached
    // load, side effect, div/mod, or BufferLoad that cannot lower to
    // predicated ldg.
    for (const PrimExpr &idx : store->indices) {
      if (HasUnsafeUnconditionalExpr(idx, /*allow_predicated_ldg=*/false)) {
        return false;
      }
    }
    return !HasUnsafeUnconditionalExpr(store->value,
                                       /*allow_predicated_ldg=*/true);
  }

  void CheckSupportedPolicyDType(const Buffer &buffer,
                                 const VarPolicyMap &policy_map,
                                 const char *kind) const {
    auto it = policy_map.find(buffer->data);
    if (it != policy_map.end() && !it->second.empty()) {
      ICHECK(ppu::IsSupportedPPUCachedElemDType(buffer->dtype))
          << "PPU " << kind
          << "_cache_policy does not support sub-byte or bool element dtype, "
             "got "
          << buffer->dtype << " for buffer " << buffer->name;
    }
  }

  // Create access pointer for the buffer at given base offset
  PrimExpr CreateAccessPtr(const Buffer &buffer, const PrimExpr &base,
                           int access_mask) {
    // access_mask: 1 = read, 2 = write
    return buffer.access_ptr(access_mask, DataType::Handle(), 1, base);
  }

  // Lower a BufferLoad to ldg intrinsic
  PrimExpr LowerToLDG(const BufferLoadNode *load, const PrimExpr &base,
                      int bits) {
    CheckSupportedPolicyDType(load->buffer, load_cache_policy_, "load");
    PrimExpr visited_base = this->VisitExpr(base);
    PrimExpr ptr = CreateAccessPtr(load->buffer, visited_base, 1);

    DataType ret_dtype;
    Op ldg_op;
    if (bits == 32) {
      ret_dtype = DataType::UInt(32);
      ldg_op = ldg32();
    } else if (bits == 64) {
      ret_dtype = DataType::UInt(32, 2);
      ldg_op = ldg64();
    } else if (bits == 128) {
      ret_dtype = DataType::UInt(32, 4);
      ldg_op = ldg128();
    } else if (bits == 256) {
      ret_dtype = DataType::UInt(32, 8);
      ldg_op = ldg256();
    } else {
      LOG(FATAL) << "Unsupported bit width for ldg: " << bits;
      return PrimExpr();
    }

    // Create ldg call
    auto ann =
        MakeCachePolicyAnnotations(load->buffer->data, load_cache_policy_);
    PrimExpr ldg_result = Call(ret_dtype, ldg_op, {ptr}, ann);

    // Reinterpret to the original dtype if needed
    if (load->dtype != ret_dtype) {
      return Call(load->dtype, builtin::reinterpret(), {ldg_result});
    }
    return ldg_result;
  }

  // Lower a predicated BufferLoad to ldg intrinsic
  PrimExpr LowerToLDGPredicated(const BufferLoadNode *load,
                                const PrimExpr &base, int bits,
                                const PrimExpr &predicate) {
    CheckSupportedPolicyDType(load->buffer, load_cache_policy_, "load");
    ffi::Optional<PrimExpr> old_predicate = current_predicate_;
    current_predicate_ = predicate;
    PrimExpr visited_base = this->VisitExpr(base);
    current_predicate_ = old_predicate;
    PrimExpr ptr = CreateAccessPtr(load->buffer, visited_base, 1);

    DataType ret_dtype;
    Op ldg_op;
    if (bits == 32) {
      ret_dtype = DataType::UInt(32);
      ldg_op = ldg32();
    } else if (bits == 64) {
      ret_dtype = DataType::UInt(32, 2);
      ldg_op = ldg64();
    } else if (bits == 128) {
      ret_dtype = DataType::UInt(32, 4);
      ldg_op = ldg128();
    } else if (bits == 256) {
      ret_dtype = DataType::UInt(32, 8);
      ldg_op = ldg256();
    } else {
      LOG(FATAL) << "Unsupported bit width for ldg: " << bits;
      return PrimExpr();
    }

    // Create predicated ldg call
    auto ann =
        MakeCachePolicyAnnotations(load->buffer->data, load_cache_policy_);
    PrimExpr ldg_result = Call(ret_dtype, ldg_op, {ptr, predicate}, ann);

    // Reinterpret to the original dtype if needed
    if (load->dtype != ret_dtype) {
      return Call(load->dtype, builtin::reinterpret(), {ldg_result});
    }
    return ldg_result;
  }

  // Lower a BufferStore to stg intrinsic
  Stmt LowerToSTG(const BufferStoreNode *store, const PrimExpr &base,
                  int bits) {
    CheckSupportedPolicyDType(store->buffer, store_cache_policy_, "store");
    PrimExpr visited_base = this->VisitExpr(base);
    PrimExpr ptr = CreateAccessPtr(store->buffer, visited_base, 2);

    // Get the value to store
    PrimExpr value = this->VisitExpr(store->value);

    // Reinterpret value to uint32xN if needed
    DataType store_dtype;
    const Op *stg_op;
    switch (bits) {
    case 32:
      store_dtype = DataType::UInt(32);
      stg_op = &stg32();
      break;
    case 64:
      store_dtype = DataType::UInt(32, 2);
      stg_op = &stg64();
      break;
    case 128:
      store_dtype = DataType::UInt(32, 4);
      stg_op = &stg128();
      break;
    case 256:
      store_dtype = DataType::UInt(32, 8);
      stg_op = &stg256();
      break;
    default:
      LOG(FATAL) << "Unsupported bit width for stg: " << bits;
      return Stmt();
    }

    // Reinterpret value if dtype doesn't match
    if (value.dtype() != store_dtype) {
      value = Call(store_dtype, builtin::reinterpret(), {value});
    }

    // Create stg call
    auto ann =
        MakeCachePolicyAnnotations(store->buffer->data, store_cache_policy_);
    return Evaluate(Call(DataType::Handle(), *stg_op, {ptr, value}, ann));
  }

  // Lower a predicated BufferStore to stg intrinsic
  Stmt LowerToSTGPredicated(const BufferStoreNode *store, const PrimExpr &base,
                            int bits, const PrimExpr &predicate) {
    CheckSupportedPolicyDType(store->buffer, store_cache_policy_, "store");
    // Set predicate context so that nested loads in base/value also use
    // predicated version
    ffi::Optional<PrimExpr> old_predicate = current_predicate_;
    current_predicate_ = predicate;

    PrimExpr visited_base = this->VisitExpr(base);
    PrimExpr ptr = CreateAccessPtr(store->buffer, visited_base, 2);

    // Get the value to store (loads inside will use predicated version)
    PrimExpr value = this->VisitExpr(store->value);

    // Restore old predicate context
    current_predicate_ = old_predicate;

    // Reinterpret value to uint32xN if needed
    DataType store_dtype;
    const Op *stg_op;
    switch (bits) {
    case 32:
      store_dtype = DataType::UInt(32);
      stg_op = &stg32();
      break;
    case 64:
      store_dtype = DataType::UInt(32, 2);
      stg_op = &stg64();
      break;
    case 128:
      store_dtype = DataType::UInt(32, 4);
      stg_op = &stg128();
      break;
    case 256:
      store_dtype = DataType::UInt(32, 8);
      stg_op = &stg256();
      break;
    default:
      LOG(FATAL) << "Unsupported bit width for stg: " << bits;
      return Stmt();
    }

    // Reinterpret value if dtype doesn't match
    if (value.dtype() != store_dtype) {
      value = Call(store_dtype, builtin::reinterpret(), {value});
    }

    // Create predicated stg call
    auto ann =
        MakeCachePolicyAnnotations(store->buffer->data, store_cache_policy_);
    return Evaluate(
        Call(DataType::Handle(), *stg_op, {ptr, value, predicate}, ann));
  }
};

using namespace tirx::transform;

static tvm::transform::Pass LowerLDGSTG() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target_opt.defined()) {
      // No target bound, skip this pass
      return f;
    }
    Target target = target_opt.value();
    if (target->kind->name != "ppu") {
      return f;
    }

    // Skip for CuTeDSL backend
    if (tl::TargetIsCuTeDSL(target)) {
      return f;
    }

    // Read pass configurations
    // Non-predicated ldg/stg: default OFF
    bool enable_non_predicated =
        ctx->GetConfig<Bool>(kEnableLowerLDGSTG, Bool(false)).value();
    // Predicated ldg/stg: default OFF
    bool enable_predicated =
        ctx->GetConfig<Bool>(kEnableLowerLDGSTGPredicated, Bool(false)).value();

    // If both are disabled, skip the pass entirely
    if (!enable_non_predicated && !enable_predicated) {
      return f;
    }

    auto *n = f.CopyOnWrite();
    arith::Analyzer analyzer;
    n->body = LowerLDGSTGRewriter(&analyzer, enable_non_predicated,
                                  enable_predicated)(n->body);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LowerLDGSTG", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.transform.LowerLDGSTG", LowerLDGSTG);
}

} // namespace tl
} // namespace tvm
