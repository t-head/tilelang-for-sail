/*!
 * \file producer_consumer_ws.cc
 * \brief Automatic PPU producer/consumer warp specialization for tile copies.
 *
 * The supported v1 shape is one unconditional, static pipeline loop containing
 * same-dtype global->shared CopyNode producers and consumer compute. All copies
 * in an iteration share one stage group and one full/empty barrier pair.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/cast.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "multi_version_buffer_rewriter.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "ppu/op/builtin.h"
#include "ppu/target_utils.h"
#include "transform/common/mbarrier.h"
#include "transform/common/pipeline_utils.h"
#include "ws_analysis.h"

namespace tvm {
namespace tl {
namespace ppu {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kPPUWSApplied = "tl.ppu_ws_applied";

using BufferDataToBufferMap =
    std::unordered_map<Var, Buffer, ObjectPtrHash, ObjectPtrEqual>;
using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

class PipelineInventory : public StmtVisitor {
public:
  static bool HasSingleSupportedLoop(const Stmt &stmt) {
    PipelineInventory inventory;
    inventory(stmt);
    return inventory.valid_ && inventory.num_pipeline_loops_ == 1;
  }

private:
  void VisitStmt_(const ForNode *op) final {
    auto annotation = op->annotations.Get("num_stages");
    if (annotation.has_value()) {
      ++num_pipeline_loops_;
      const auto *stages = annotation.value().as<IntImmNode>();
      const int64_t *extent = as_const_int(op->extent);
      const int64_t *min = as_const_int(op->min);
      if (control_depth_ != 0 || stages == nullptr || stages->value < 2 ||
          extent == nullptr || *extent <= 0 || min == nullptr || *min != 0 ||
          op->kind != ForKind::kSerial) {
        valid_ = false;
      }
    }
    ++control_depth_;
    VisitStmt(op->body);
    --control_depth_;
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    ++control_depth_;
    VisitStmt(op->then_case);
    if (op->else_case.defined()) {
      VisitStmt(op->else_case.value());
    }
    --control_depth_;
  }

  int control_depth_{0};
  int num_pipeline_loops_{0};
  bool valid_{true};
};

class BufferDataToBufferCollector : public StmtExprVisitor {
public:
  static BufferDataToBufferMap Collect(const Stmt &stmt) {
    BufferDataToBufferCollector collector;
    collector(stmt);
    return std::move(collector.result_);
  }

private:
  void VisitStmt_(const SBlockRealizeNode *op) final {
    CollectBuffers(op->block);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    CollectBuffers(GetRef<SBlock>(op));
    StmtExprVisitor::VisitStmt_(op);
  }

  void CollectBuffers(const SBlock &block) {
    for (const Buffer &buffer : block->alloc_buffers) {
      result_.emplace(buffer->data, buffer);
    }
  }

  BufferDataToBufferMap result_;
};

struct BufferDataAccessInfo {
  bool read{false};
  bool write{false};
  bool opaque{false};
  bool HasAnyAccess() const { return read || write || opaque; }
};

BufferDataAccessInfo
AnalyzeBufferDataAccess(const Stmt &stmt, const Var &buffer_data,
                        const BufferDataToBufferMap &buffer_map) {
  class Detector : public StmtExprVisitor {
  public:
    Detector(Var buffer_data, const BufferDataToBufferMap &buffer_map)
        : buffer_data_(std::move(buffer_data)), buffer_map_(buffer_map) {}

    BufferDataAccessInfo Result() const { return result_; }

  private:
    void VisitExpr_(const BufferLoadNode *op) final {
      if (op->buffer->data.same_as(buffer_data_)) {
        result_.read = true;
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      if (op->buffer->data.same_as(buffer_data_)) {
        result_.write = true;
      }
      StmtExprVisitor::VisitStmt_(op);
    }

    void VisitExpr_(const VarNode *op) final {
      if (GetRef<Var>(op).same_as(buffer_data_)) {
        result_.opaque = true;
      }
    }

    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(builtin::address_of()) && op->args.size() == 1) {
        if (const auto *base_load = op->args[0].as<BufferLoadNode>()) {
          if (base_load->buffer->data.same_as(buffer_data_)) {
            result_.opaque = true;
          }
          for (const PrimExpr &index : base_load->indices) {
            VisitExpr(index);
          }
          return;
        }
      }
      if (op->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(op->args.size(), 3);
        const auto *base_load = op->args[0].as<BufferLoadNode>();
        ICHECK(base_load);
        if (base_load->buffer->data.same_as(buffer_data_)) {
          MarkAccess(op->args[2]);
        }
        for (const PrimExpr &index : base_load->indices) {
          VisitExpr(index);
        }
        VisitExpr(op->args[1]);
        return;
      }
      if (op->op.same_as(builtin::tvm_access_ptr())) {
        ICHECK_EQ(op->args.size(), 5);
        const auto *var = op->args[1].as<VarNode>();
        ICHECK(var);
        auto it = buffer_map_.find(GetRef<Var>(var));
        if (GetRef<Var>(var).same_as(buffer_data_) ||
            (it != buffer_map_.end() &&
             it->second->data.same_as(buffer_data_))) {
          MarkAccess(op->args[4]);
        }
        VisitExpr(op->args[2]);
        VisitExpr(op->args[3]);
        return;
      }
      auto tile_op = ParseOperator(GetRef<Call>(op));
      if (tile_op.defined()) {
        AccessRegions access = tile_op->GetAccessRegions();
        if (!access.reads.empty() || !access.writes.empty()) {
          MarkRegions(access.reads, /*write=*/false);
          MarkRegions(access.writes, /*write=*/true);
          for (const PrimExpr &arg : op->args) {
            if (!IsRegionArgument(arg, access)) {
              VisitExpr(arg);
            }
          }
          return;
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    bool IsRegionArgument(const PrimExpr &arg,
                          const AccessRegions &access) const {
      if (const auto *call = arg.as<CallNode>()) {
        if (call->op.same_as(tl::region())) {
          return true;
        }
      }
      const auto *load = arg.as<BufferLoadNode>();
      if (load == nullptr) {
        return false;
      }
      for (const Array<BufferRegion> *regions :
           {&access.reads, &access.writes}) {
        for (const BufferRegion &region : *regions) {
          if (!load->buffer.same_as(region->buffer) ||
              load->indices.size() != region->region.size()) {
            continue;
          }
          bool matches = true;
          for (size_t i = 0; i < load->indices.size(); ++i) {
            matches = matches && ffi::StructuralEqual()(load->indices[i],
                                                        region->region[i]->min);
          }
          if (matches) {
            return true;
          }
        }
      }
      return false;
    }

    void MarkRegions(const Array<BufferRegion> &regions, bool write) {
      for (const BufferRegion &region : regions) {
        if (region->buffer->data.same_as(buffer_data_)) {
          if (write) {
            result_.write = true;
          } else {
            result_.read = true;
          }
        }
        for (const Range &range : region->region) {
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
      }
    }

    void MarkAccess(const PrimExpr &rw_expr) {
      int rw_mask = 3;
      if (const int64_t *imm = as_const_int(rw_expr)) {
        rw_mask = static_cast<int>(*imm);
      }
      result_.read |= (rw_mask & 1) != 0;
      result_.write |= (rw_mask & 2) != 0;
    }

    Var buffer_data_;
    const BufferDataToBufferMap &buffer_map_;
    BufferDataAccessInfo result_;
  };

  Detector detector(buffer_data, buffer_map);
  detector(stmt);
  return detector.Result();
}

class ScalarAccessCollector : public StmtExprVisitor {
public:
  static std::pair<VarSet, VarSet> Collect(const Stmt &stmt) {
    ScalarAccessCollector collector;
    collector(stmt);
    return {std::move(collector.defs_), std::move(collector.uses_)};
  }

private:
  void VisitStmt_(const BindNode *op) final {
    VisitExpr(op->value);
    defs_.insert(op->var);
  }

  void VisitExpr_(const VarNode *op) final { uses_.insert(GetRef<Var>(op)); }

  VarSet defs_;
  VarSet uses_;
};

bool ContainsGlobalToSharedCopy(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (found) {
      return;
    }
    const auto *call = node.as<CallNode>();
    if (call == nullptr) {
      return;
    }
    auto tile_op = ParseOperator(GetRef<Call>(call));
    if (const auto *copy = tile_op.as<CopyNode>()) {
      found = IsGlobalBuffer(copy->src) && IsSharedBuffer(copy->dst);
    }
  });
  return found;
}

bool ContainsRawControl(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (!found) {
      if (const auto *call = node.as<CallNode>()) {
        found = IsPPUWSControlCall(call);
      }
    }
  });
  return found;
}

bool ContainsImplicitWarpQuery(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (const auto *call = node.as<CallNode>()) {
      found = found || call->op.same_as(tl::get_warp_idx()) ||
              call->op.same_as(tl::get_warp_idx_sync()) ||
              call->op.same_as(tl::get_warp_group_idx());
    }
  });
  return found;
}

bool HasNonRestrictParams(const PrimFunc &f) {
  if (auto params = f->GetAttr<Array<Var>>(tl::attr::kNonRestrictParams)) {
    if (!params.value().empty()) {
      return true;
    }
  }
  bool found = false;
  PostOrderVisit(f->body, [&](const ObjectRef &node) {
    const auto *block = node.as<SBlockNode>();
    if (block == nullptr) {
      return;
    }
    if (auto params = block->annotations.Get(tl::attr::kNonRestrictParams)) {
      const auto *array = params.value().as<ArrayObj>();
      found = found || array == nullptr || array->size() != 0;
    }
  });
  return found;
}

Copy GetDirectCopy(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateNode>();
  if (eval == nullptr) {
    return Copy();
  }
  const auto *call = eval->value.as<CallNode>();
  if (call == nullptr) {
    return Copy();
  }
  auto tile_op = ParseOperator(GetRef<Call>(call));
  return tile_op.as<CopyNode>() != nullptr ? Downcast<Copy>(tile_op) : Copy();
}

bool ExprContainsBufferLoad(const PrimExpr &expr) {
  bool found = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    found = found || node.as<BufferLoadNode>() != nullptr;
  });
  return found;
}

bool CopyHasBufferAddressDependency(const Copy &copy) {
  for (const Array<Range> *ranges : {&copy->src_range, &copy->dst_range}) {
    for (const Range &range : *ranges) {
      if (ExprContainsBufferLoad(range->min) ||
          ExprContainsBufferLoad(range->extent)) {
        return true;
      }
    }
  }
  return (copy->dst_block.defined() &&
          ExprContainsBufferLoad(copy->dst_block.value())) ||
         (copy->src_oob_safe_value.defined() &&
          ExprContainsBufferLoad(copy->src_oob_safe_value.value()));
}

Call GetDirectTileCall(const Stmt &stmt) {
  return Downcast<Call>(Downcast<Evaluate>(stmt)->value);
}

struct PipelinePlan {
  For loop;
  int num_stages{0};
  Array<Stmt> statements;
  PPUWSTileStmtKind producer_kind{PPUWSTileStmtKind::kConsumer};
  int producer_thread_extent{0};
  int consumer_thread_extent{0};
  Array<Stmt> producers;
  Array<Stmt> consumers;
  Array<Stmt> prelude;
  Array<Stmt> postlude;
  std::vector<Var> producer_destinations;
  int wait_position{0};
  int release_position{0};
};

class ThreadIndexRemapper : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt stmt, Var thread_var, PrimExpr replacement) {
    ThreadIndexRemapper remapper(std::move(thread_var), std::move(replacement));
    return remapper(std::move(stmt));
  }

private:
  ThreadIndexRemapper(Var thread_var, PrimExpr replacement)
      : thread_var_(std::move(thread_var)),
        replacement_(std::move(replacement)) {}

  PrimExpr VisitExpr_(const VarNode *op) final {
    if (GetRef<Var>(op).same_as(thread_var_)) {
      return replacement_;
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Var thread_var_;
  PrimExpr replacement_;
};

class MVBStageIndexRemover : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(mvb_stage_index())) {
      ICHECK_EQ(op->args.size(), 1U);
      return VisitExpr(op->args[0]);
    }
    return StmtExprMutator::VisitExpr_(op);
  }
};

Stmt MakeParityWait(const Buffer &barriers, PrimExpr id, PrimExpr parity) {
  return Evaluate(
      Call(DataType::Handle(), mbarrier_wait_parity(),
           {MakeBarrierRef(barriers, std::move(id)), std::move(parity)}));
}

Stmt MakeArrive(const Buffer &barriers, PrimExpr id) {
  return Evaluate(Call(DataType::Handle(), builtin::ptx_arrive_barrier(),
                       {MakeBarrierRef(barriers, std::move(id))}));
}

Stmt MakeAsyncArrive(const Buffer &barriers, PrimExpr id) {
  return Evaluate(Call(DataType::Handle(), tl::ptx_cp_async_barrier_noinc(),
                       {MakeBarrierRef(barriers, std::move(id))}));
}

class ProducerConsumerWSRewriter : public StmtExprMutator {
public:
  static bool Validate(const PrimFunc &f, const Target &target,
                       int64_t configured_producer_threads) {
    ProducerConsumerWSRewriter rewriter(f->body, /*validate_only=*/true);
    rewriter.target_ = target;
    rewriter.configured_producer_threads_ = configured_producer_threads;
    rewriter(f->body);
    return rewriter.validated_;
  }

  static PrimFunc Substitute(PrimFunc f, int64_t configured_producer_threads) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value()) {
      return f;
    }
    ProducerConsumerWSRewriter rewriter(f->body, /*validate_only=*/false);
    rewriter.target_ = target.value();
    rewriter.configured_producer_threads_ = configured_producer_threads;
    f.CopyOnWrite()->body = rewriter(f->body);
    if (rewriter.transformed_) {
      f = WithAttr(std::move(f), kPPUWSApplied, IntImm(DataType::Int(32), 1));
    }
    return f;
  }

private:
  ProducerConsumerWSRewriter(const Stmt &body, bool validate_only)
      : validate_only_(validate_only) {
    PostOrderVisit(body, [this](const ObjectRef &node) {
      const auto *block = node.as<SBlockNode>();
      if (block == nullptr) {
        return;
      }
      if (auto layouts = block->annotations.Get(attr::kLayoutMap)) {
        for (const auto &[var, layout] : Downcast<Map<Var, Layout>>(*layouts)) {
          annotated_layouts_.Set(var, layout);
        }
      }
    });
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        IterVar old_thread = thread_iv_;
        Optional<PrimExpr> old_num_threads = num_threads_;
        const SBlockRealizeNode *old_thread_scope_block = thread_scope_block_;
        thread_iv_ = iv;
        num_threads_ = std::nullopt;
        Stmt scope_body = op->body;
        while (const auto *scope_attr = scope_body.as<AttrStmtNode>()) {
          if (scope_attr->attr_key != tirx::attr::thread_extent) {
            break;
          }
          scope_body = scope_attr->body;
        }
        thread_scope_block_ = scope_body.as<SBlockRealizeNode>();
        AttrStmt attr = Downcast<AttrStmt>(StmtExprMutator::VisitStmt_(op));
        if (num_threads_.defined()) {
          thread_iv_.CopyOnWrite()->dom = {0, num_threads_.value()};
          attr.CopyOnWrite()->node = thread_iv_;
          attr.CopyOnWrite()->value = num_threads_.value();
        }
        thread_scope_block_ = old_thread_scope_block;
        num_threads_ = old_num_threads;
        thread_iv_ = old_thread;
        return attr;
      }
      if (iv->thread_tag == "threadIdx.y" || iv->thread_tag == "threadIdx.z") {
        bool old_unsupported = unsupported_thread_geometry_;
        unsupported_thread_geometry_ = old_unsupported || !is_one(op->value);
        Stmt result = StmtExprMutator::VisitStmt_(op);
        unsupported_thread_geometry_ = old_unsupported;
        return result;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SBlockRealizeNode *op) final {
    if (op != thread_scope_block_ || !thread_iv_.defined() ||
        !op->iter_values.empty() || !is_one(op->predicate) ||
        op->block->init.defined()) {
      return StmtExprMutator::VisitStmt_(op);
    }
    Optional<PipelinePlan> plan = AnalyzeBlock(op->block);
    if (!plan.has_value()) {
      return StmtExprMutator::VisitStmt_(op);
    }
    if (validate_only_) {
      validated_ = true;
      return GetRef<SBlockRealize>(op);
    }
    return BuildWSBlock(op, plan.value());
  }

  Optional<PipelinePlan> AnalyzePipelineStructure(const SBlock &block) const {
    const int64_t *threads = as_const_int(thread_iv_->dom->extent);
    // Splitting only threadIdx.x cannot account for additional y/z planes.
    if (unsupported_thread_geometry_ || threads == nullptr || *threads <= 0 ||
        *threads % 32 != 0) {
      return std::nullopt;
    }
    int64_t producer_threads = configured_producer_threads_ == 0
                                   ? *threads
                                   : configured_producer_threads_;
    auto max_threads = target_->GetAttr<Integer>("max_threads_per_block");
    if (!max_threads.has_value()) {
      max_threads = target_->GetAttr<Integer>("max_num_threads");
    }
    int64_t max_thread_count =
        max_threads.has_value() ? max_threads.value()->value : 1024;
    if (producer_threads > max_thread_count ||
        *threads > max_thread_count - producer_threads ||
        producer_threads > std::numeric_limits<int>::max() - *threads) {
      return std::nullopt;
    }

    Array<Stmt> block_statements = NormalizePipelineBody(block->body);
    int loop_position = -1;
    For loop;
    int num_stages = 0;
    for (size_t i = 0; i < block_statements.size(); ++i) {
      const auto *candidate = block_statements[i].as<ForNode>();
      if (candidate == nullptr) {
        continue;
      }
      auto annotation = candidate->annotations.Get("num_stages");
      if (!annotation.has_value()) {
        continue;
      }
      if (loop_position >= 0) {
        return std::nullopt;
      }
      const auto *stages = annotation.value().as<IntImmNode>();
      if (stages == nullptr) {
        return std::nullopt;
      }
      loop_position = static_cast<int>(i);
      loop = GetRef<For>(candidate);
      num_stages = static_cast<int>(stages->value);
    }
    if (loop_position < 0 ||
        (loop->step.defined() && !is_one(loop->step.value()))) {
      return std::nullopt;
    }

    PipelinePlan plan;
    plan.loop = loop;
    plan.num_stages = num_stages;
    plan.producer_thread_extent = static_cast<int>(producer_threads);
    plan.consumer_thread_extent = static_cast<int>(*threads);
    for (int i = 0; i < loop_position; ++i) {
      plan.prelude.push_back(block_statements[i]);
    }
    for (size_t i = loop_position + 1; i < block_statements.size(); ++i) {
      plan.postlude.push_back(block_statements[i]);
    }
    FlattenPPUWSSeqStmt(loop->body, &plan.statements);
    if (plan.statements.empty()) {
      return std::nullopt;
    }
    return plan;
  }

  bool ClassifyPipelineStatements(PipelinePlan *plan) const {
    bool seen_consumer = false;
    VarSet producer_destination_set;
    for (const Stmt &stmt : plan->statements) {
      if (stmt.as<BindNode>() || IsPipelineDeclarationStmt(stmt) ||
          stmt.as<IfThenElseNode>()) {
        return false;
      }
      Copy copy = GetDirectCopy(stmt);
      if (copy.defined() && IsGlobalBuffer(copy->src) &&
          IsSharedBuffer(copy->dst)) {
        if (seen_consumer || CopyHasBufferAddressDependency(copy) ||
            !producer_destination_set.insert(copy->dst->data).second) {
          return false;
        }
        PPUWSCopyClassification classification = ClassifyPPUWSCopy(
            copy, target_, plan->producer_thread_extent, annotated_layouts_);
        if (!classification.selection.supported ||
            !IsPPUWSProducer(classification.kind)) {
          return false;
        }
        PPUWSTileStmtKind kind = classification.kind;
        if (plan->producer_kind != PPUWSTileStmtKind::kConsumer &&
            plan->producer_kind != kind) {
          return false;
        }
        plan->producer_kind = kind;
        plan->producers.push_back(stmt);
        plan->producer_destinations.push_back(copy->dst->data);
      } else {
        if (ContainsGlobalToSharedCopy(stmt)) {
          return false;
        }
        seen_consumer = true;
        plan->consumers.push_back(stmt);
      }
    }
    return !plan->producers.empty() && !plan->consumers.empty() &&
           IsPPUWSProducer(plan->producer_kind);
  }

  bool AnalyzePipelineDependencies(const SBlock &block,
                                   PipelinePlan *plan) const {
    BufferDataToBufferMap buffer_map =
        BufferDataToBufferCollector::Collect(block->body);
    for (const Buffer &buffer : block->alloc_buffers) {
      buffer_map.emplace(buffer->data, buffer);
    }
    VarSet producer_var_uses;
    for (const Stmt &producer : plan->producers) {
      auto access = ScalarAccessCollector::Collect(producer);
      producer_var_uses.insert(access.second.begin(), access.second.end());
    }
    if (plan->producer_thread_extent != plan->consumer_thread_extent &&
        producer_var_uses.count(thread_iv_->var)) {
      return false;
    }
    for (const Stmt &stmt : plan->prelude) {
      auto access = ScalarAccessCollector::Collect(stmt);
      for (const Var &def : access.first) {
        if (producer_var_uses.count(def)) {
          return false;
        }
      }
    }

    int earliest_read = static_cast<int>(plan->consumers.size());
    int latest_access = -1;
    for (const Var &destination : plan->producer_destinations) {
      int first_read = -1;
      int last_access = -1;
      for (size_t i = 0; i < plan->consumers.size(); ++i) {
        BufferDataAccessInfo access = AnalyzeBufferDataAccess(
            plan->consumers[i], destination, buffer_map);
        if (access.write || access.opaque) {
          return false;
        }
        if (access.read && first_read < 0) {
          first_read = static_cast<int>(i);
        }
        if (access.HasAnyAccess()) {
          last_access = static_cast<int>(i);
        }
      }
      if (first_read < 0) {
        return false;
      }
      earliest_read = std::min(earliest_read, first_read);
      latest_access = std::max(latest_access, last_access);
      for (const Stmt &stmt : plan->prelude) {
        if (AnalyzeBufferDataAccess(stmt, destination, buffer_map)
                .HasAnyAccess()) {
          return false;
        }
      }
      for (const Stmt &stmt : plan->postlude) {
        if (AnalyzeBufferDataAccess(stmt, destination, buffer_map)
                .HasAnyAccess()) {
          return false;
        }
      }
    }
    plan->wait_position = earliest_read;
    plan->release_position = latest_access + 1;

    for (const Stmt &producer : plan->producers) {
      Copy copy = GetDirectCopy(producer);
      // Opaque source access may write through a bare pointer after WS changes
      // execution order.
      auto source_has_write_or_opaque = [&](const Stmt &stmt) {
        BufferDataAccessInfo access =
            AnalyzeBufferDataAccess(stmt, copy->src->data, buffer_map);
        return access.write || access.opaque;
      };
      for (const Stmt &stmt : plan->prelude) {
        if (source_has_write_or_opaque(stmt)) {
          return false;
        }
      }
      for (const Stmt &stmt : plan->postlude) {
        if (source_has_write_or_opaque(stmt)) {
          return false;
        }
      }
      for (const Stmt &stmt : plan->consumers) {
        if (source_has_write_or_opaque(stmt)) {
          return false;
        }
      }
    }
    return true;
  }

  Optional<PipelinePlan> AnalyzeBlock(const SBlock &block) const {
    Optional<PipelinePlan> maybe_plan = AnalyzePipelineStructure(block);
    if (!maybe_plan.has_value()) {
      return std::nullopt;
    }
    PipelinePlan plan = maybe_plan.value();
    if (!ClassifyPipelineStatements(&plan)) {
      return std::nullopt;
    }
    ICHECK(configured_producer_threads_ == 0 ||
           plan.consumer_thread_extent == 128 ||
           plan.consumer_thread_extent == 256)
        << "tl.ppu_ws_producer_threads=" << configured_producer_threads_
        << " requires 128 or 256 consumer threads; got "
        << plan.consumer_thread_extent;
    if (!AnalyzePipelineDependencies(block, &plan)) {
      return std::nullopt;
    }
    return plan;
  }

  Stmt BuildProducerCopy(const Stmt &producer,
                         PPUWSTileStmtKind producer_kind) const {
    Call copy_call = GetDirectTileCall(producer);
    auto annotations = copy_call->annotations;
    bool automatic = !annotations.count("prefer_instruction");
    annotations.Set(attr::kAsyncCopyNoImplicitCommitWait,
                    IntImm(DataType::Int(32), 1));
    annotations.erase(kPPUWSAiuFallbackCommit);
    if (producer_kind == PPUWSTileStmtKind::kCpAsyncProducer) {
      annotations.Set(kPPUWSRequireAsync, IntImm(DataType::Int(32), 1));
    } else {
      annotations.erase(kPPUWSRequireAsync);
      if (automatic) {
        annotations.Set(kPPUWSAiuFallbackCommit, IntImm(DataType::Int(32), 1));
      }
    }
    return Evaluate(Call(copy_call->dtype, copy_call->op, copy_call->args,
                         annotations, copy_call->span));
  }

  Stmt BuildWSBlock(const SBlockRealizeNode *orig_realize,
                    const PipelinePlan &plan) {
    const For &loop = plan.loop;
    PrimExpr producer_extent =
        IntImm(DataType::Int(32), plan.producer_thread_extent);
    PrimExpr consumer_extent =
        IntImm(DataType::Int(32), plan.consumer_thread_extent);
    PrimExpr linear_index = loop->loop_var - loop->min;
    PrimExpr stages = make_const(linear_index.dtype(), plan.num_stages);
    PrimExpr stage =
        tvm::cast(DataType::Int(32), FloorMod(linear_index, stages));
    PrimExpr parity = tvm::cast(DataType::Int(32),
                                FloorMod(FloorDiv(linear_index, stages),
                                         make_const(linear_index.dtype(), 2)));
    PrimExpr opposite_parity =
        bitwise_xor(parity, IntImm(DataType::Int(32), 1));

    Buffer barriers =
        CreateMBarrierBuffer(injected_mbarrier_name_, 2 * plan.num_stages);
    Array<PrimExpr> arrive_counts;
    for (int i = 0; i < plan.num_stages; ++i) {
      arrive_counts.push_back(producer_extent);
    }
    for (int i = 0; i < plan.num_stages; ++i) {
      arrive_counts.push_back(consumer_extent);
    }
    PrimExpr full_id = stage;
    PrimExpr empty_id = IntImm(DataType::Int(32), plan.num_stages) + stage;

    Array<Stmt> producer_body;
    producer_body.push_back(
        MakeParityWait(barriers, empty_id, opposite_parity));
    PPUWSTileStmtKind producer_kind = plan.producer_kind;
    for (const Stmt &producer : plan.producers) {
      producer_body.push_back(BuildProducerCopy(producer, producer_kind));
    }
    if (producer_kind == PPUWSTileStmtKind::kCpAsyncProducer) {
      producer_body.push_back(
          Evaluate(Call(DataType::Handle(), builtin::ptx_commit_group(), {})));
    }
    producer_body.push_back(MakeAsyncArrive(barriers, full_id));

    Array<Stmt> consumer_body;
    for (size_t i = 0; i < plan.consumers.size(); ++i) {
      if (static_cast<int>(i) == plan.wait_position) {
        consumer_body.push_back(MakeParityWait(barriers, full_id, parity));
      }
      consumer_body.push_back(plan.consumers[i]);
      if (static_cast<int>(i + 1) == plan.release_position) {
        consumer_body.push_back(MakeArrive(barriers, empty_id));
      }
    }

    Map<String, Any> loop_annotations;
    for (const auto &[key, value] : loop->annotations) {
      if (key != "num_stages" && key != "tl_pipeline_order" &&
          key != "tl_pipeline_stage" && key != "software_pipeline_order" &&
          key != "software_pipeline_stage") {
        loop_annotations.Set(key, value);
      }
    }
    For producer_loop(loop->loop_var, loop->min, loop->extent, ForKind::kSerial,
                      SeqStmt(producer_body), Optional<IterVar>(),
                      loop_annotations, loop->step, loop->span);
    For consumer_loop(loop->loop_var, loop->min, loop->extent, ForKind::kSerial,
                      SeqStmt(consumer_body), Optional<IterVar>(),
                      loop_annotations, loop->step, loop->span);

    Var tx = thread_iv_->var;
    PrimExpr consumer_tx = tx - producer_extent;
    Array<Stmt> consumer_parts;
    for (const Stmt &stmt : plan.prelude) {
      consumer_parts.push_back(
          ThreadIndexRemapper::Rewrite(stmt, tx, consumer_tx));
    }
    consumer_parts.push_back(
        ThreadIndexRemapper::Rewrite(consumer_loop, tx, consumer_tx));
    for (const Stmt &stmt : plan.postlude) {
      consumer_parts.push_back(
          ThreadIndexRemapper::Rewrite(stmt, tx, consumer_tx));
    }
    Stmt consumer = consumer_parts.size() == 1 ? consumer_parts[0]
                                               : SeqStmt(consumer_parts);
    Stmt split = IfThenElse(LT(tx, producer_extent), producer_loop, consumer);
    Array<IntImm> partitions = {Downcast<IntImm>(producer_extent),
                                Downcast<IntImm>(consumer_extent)};
    split = AttrStmt(partitions, tl::attr::kWarpSpecializationScope, 0, split);

    SBlock new_block = orig_realize->block;
    auto *block_ptr = new_block.CopyOnWrite();
    block_ptr->body = split;
    block_ptr->alloc_buffers.push_back(barriers);
    Map<Var, Array<PrimExpr>> barrier_init;
    if (block_ptr->annotations.count("barrier_init")) {
      auto existing = Downcast<Map<Var, Array<PrimExpr>>>(
          block_ptr->annotations.Get("barrier_init").value());
      for (const auto &[key, value] : existing) {
        barrier_init.Set(key, value);
      }
    }
    barrier_init.Set(barriers->data, arrive_counts);
    auto annotations = block_ptr->annotations;
    annotations.Set("barrier_init", barrier_init);
    block_ptr->annotations = std::move(annotations);

    SBlockRealize result = GetRef<SBlockRealize>(orig_realize);
    result.CopyOnWrite()->block = new_block;
    num_threads_ = producer_extent + consumer_extent;
    transformed_ = true;
    return result;
  }

  bool validate_only_{false};
  bool validated_{false};
  bool transformed_{false};
  bool unsupported_thread_geometry_{false};
  Target target_;
  Map<Var, Layout> annotated_layouts_;
  int64_t configured_producer_threads_{0};
  IterVar thread_iv_;
  const SBlockRealizeNode *thread_scope_block_{nullptr};
  Optional<PrimExpr> num_threads_;
};

} // namespace

tvm::transform::Pass ProducerConsumerWarpSpecialized() {
  using namespace tirx::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    if (ctx->GetConfig(kDisableWarpSpecialized, Optional<Bool>())
            .value_or(false) ||
        f->HasNonzeroAttr(kPPUWSApplied) ||
        HasPPUManualWarpSpecialization(f->body) ||
        ContainsRawControl(f->body) || ContainsImplicitWarpQuery(f->body) ||
        HasNonRestrictParams(f)) {
      return f;
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPPU(target.value()) ||
        !TargetPPUHasMBarrier(target.value())) {
      return f;
    }
    int64_t configured_producer_threads =
        ctx->GetConfig<Integer>(kPPUWSProducerThreads, Integer(0))
            .value()
            ->value;
    ICHECK(configured_producer_threads == 0 ||
           configured_producer_threads == 32 ||
           configured_producer_threads == 64)
        << "tl.ppu_ws_producer_threads must be 0 (match consumers), 32, or 64; "
           "got "
        << configured_producer_threads;
    if (!PipelineInventory::HasSingleSupportedLoop(f->body) ||
        !ProducerConsumerWSRewriter::Validate(f, target.value(),
                                              configured_producer_threads)) {
      return f;
    }

    PrimFunc original = f;
    PrimFunc versioned = std::move(f);
    if (!ApplyPPUWSMultiVersionBufferRewriter(&versioned)) {
      return original;
    }
    PrimFunc result = ProducerConsumerWSRewriter::Substitute(
        std::move(versioned), configured_producer_threads);
    if (!result->HasNonzeroAttr(kPPUWSApplied)) {
      return original;
    }
    result.CopyOnWrite()->body = MVBStageIndexRemover()(result->body);
    return result;
  };
  return CreatePrimFuncPass(pass_func, 0,
                            "tl.ppu.ProducerConsumerWarpSpecialized", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.ppu.transform.ProducerConsumerWarpSpecialized",
                        ProducerConsumerWarpSpecialized);
}

} // namespace ppu
} // namespace tl
} // namespace tvm
