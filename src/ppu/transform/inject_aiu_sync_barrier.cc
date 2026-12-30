/*!
 * \brief Inject commit/wait sync barriers for AIU loads in stage=0 loops
 * \file inject_aiu_sync_barrier.cc
 */
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cuda/op/builtin.h"
#include "ppu/op/builtin.h"
#include "ppu/op/copy.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

// Forward declaration: defined in transform/inject_pipeline.cc.
namespace software_pipeline {
Stmt LowerAsyncCommitWaitAttrs(const Stmt &stmt);
} // namespace software_pipeline

/*!
 * \brief Check if a statement is an async_scope AttrStmt (pipeline-managed).
 * Statements wrapped in async_scope have their commit/wait handled by
 * InjectSoftwarePipeline and should not be processed by this pass.
 */
bool IsAsyncScope(const Stmt &stmt) {
  if (auto *attr = stmt.as<AttrStmtNode>()) {
    return attr->attr_key == s_tir::attr::async_scope;
  }
  return false;
}

// Only inspect loads whose synchronization is visible to this pass. Pipeline
// scopes are opaque, even when nested below a branch or another container.
class CompilerAIULoadCollector : public StmtExprVisitor {
public:
  explicit CompilerAIULoadCollector(bool conditional_only = false)
      : conditional_only_(conditional_only) {}

  Array<Call> Collect(const Stmt &stmt) {
    VisitStmt(stmt);
    return loads_;
  }

private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != s_tir::attr::async_scope) {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    bool old = in_branch_;
    in_branch_ = true;
    StmtExprVisitor::VisitStmt_(op);
    in_branch_ = old;
  }

  void VisitExpr_(const CallNode *op) final {
    if ((!conditional_only_ || in_branch_) && ppu::IsCompilerSyncAiuLoad(op)) {
      loads_.push_back(GetRef<Call>(op));
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  const bool conditional_only_;
  bool in_branch_ = false;
  Array<Call> loads_;
};

bool ContainsAIULoad(const Stmt &stmt) {
  return !CompilerAIULoadCollector().Collect(stmt).empty();
}

using AIUPointerAliasMap = std::unordered_map<const VarNode *, PrimExpr>;

class AIUPointerAliasCollector : public StmtExprVisitor {
public:
  static AIUPointerAliasMap Collect(const Stmt &stmt) {
    AIUPointerAliasCollector collector;
    collector.VisitStmt(stmt);
    return std::move(collector.aliases_);
  }

private:
  void AddAlias(const Var &var, const PrimExpr &value) {
    if (!var->dtype.is_handle()) {
      return;
    }
    auto it = aliases_.find(var.get());
    if (it == aliases_.end()) {
      aliases_.emplace(var.get(), value);
    } else if (it->second.defined() &&
               !ffi::StructuralEqual()(it->second, value)) {
      // Conflicting aliases make the destination unknown, forcing conservative
      // waits.
      it->second = PrimExpr();
    }
  }

  void VisitStmt_(const BindNode *op) final {
    AddAlias(op->var, op->value);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const LetNode *op) final {
    AddAlias(op->var, op->value);
    StmtExprVisitor::VisitExpr_(op);
  }

  AIUPointerAliasMap aliases_;
};

/*!
 * \brief Check if a statement already contains a commit scope, in either the
 * AttrStmt form (async_commit_queue_scope) or the lowered call form
 * (Evaluate(ptx_commit_group())) emitted by InjectSoftwarePipeline.
 */
bool ContainsCommitScope(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (auto *attr = node.as<AttrStmtNode>()) {
      if (attr->attr_key == s_tir::attr::async_commit_queue_scope) {
        found = true;
      }
    } else if (auto *eval = node.as<EvaluateNode>()) {
      if (auto *call = eval->value.as<CallNode>()) {
        if (call->op.same_as(builtin::ptx_commit_group())) {
          found = true;
        }
      }
    }
  });
  return found;
}

/*!
 * \brief Wrap a statement with async_commit_queue_scope (queue_id=0).
 */
Stmt MakeCommit(const Stmt &body) {
  return AttrStmt(make_zero(DataType::Int(32)),
                  s_tir::attr::async_commit_queue_scope,
                  IntImm(DataType::Int(32), 0), body);
}

/*!
 * \brief Wrap a statement with async_wait_queue_scope (queue_id=0,
 * cnt=wait_count).
 * \param body The statement to wrap.
 * \param wait_count The number of in-flight groups to allow (N in wait<N>).
 *        wait_count=0 means wait for ALL pending groups to complete.
 */
Stmt MakeWait(const Stmt &body, int wait_count) {
  auto zero = make_zero(DataType::Int(32));
  return AttrStmt(zero, s_tir::attr::async_wait_queue_scope,
                  IntImm(DataType::Int(32), 0),
                  AttrStmt(zero, s_tir::attr::async_wait_inflight_count,
                           IntImm(DataType::Int(32), wait_count), body));
}

const AttrStmtNode *MatchWaitAllScope(const Stmt &stmt) {
  const auto *queue = stmt.as<AttrStmtNode>();
  if (queue == nullptr ||
      queue->attr_key != s_tir::attr::async_wait_queue_scope ||
      !is_zero(queue->value)) {
    return nullptr;
  }
  const auto *count = queue->body.as<AttrStmtNode>();
  if (count == nullptr ||
      count->attr_key != s_tir::attr::async_wait_inflight_count ||
      !is_zero(count->value)) {
    return nullptr;
  }
  return count;
}

/*!
 * \brief A pending commit group, or a conservative batch across branches.
 * Entries retain FIFO order. Conditional batches only track destinations:
 * functions containing conditional AIU loads always wait for all groups.
 */
struct PendingGroup {
  std::unordered_set<const VarNode *> dst_vars;
  // An unresolved destination may alias any buffer accessed by a later stmt.
  bool unknown_destination = false;
  // Container exits summarize destinations, not a fixed number of commits.
  bool unknown_count = false;

  bool HasDestination() const {
    return unknown_destination || !dst_vars.empty();
  }

  void ClearDestinations() {
    dst_vars.clear();
    unknown_destination = false;
  }

  void MergeDestinations(const PendingGroup &other) {
    dst_vars.insert(other.dst_vars.begin(), other.dst_vars.end());
    unknown_destination = unknown_destination || other.unknown_destination;
  }
};

class AIUSyncBarrierInjector : public StmtExprMutator {
public:
  AIUSyncBarrierInjector(bool wait_all, AIUPointerAliasMap pointer_aliases)
      : wait_all_(wait_all), pointer_aliases_(std::move(pointer_aliases)) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == s_tir::attr::async_scope ||
        op->attr_key == s_tir::attr::async_commit_queue_scope) {
      // The surrounding scope already owns the group's commit boundary.
      return GetRef<Stmt>(op);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    // A commit in one branch must not suppress insertion in another branch.
    return InjectCommitInto(StmtExprMutator::VisitStmt_(op));
  }

  Stmt VisitStmt_(const ForNode *op) final {
    return VisitLoop(GetRef<For>(op));
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    return VisitLoop(GetRef<While>(op), op->condition);
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    return SeqStmt(RewriteSeq(op->seq));
  }

  template <typename LoopRef>
  Stmt VisitLoop(LoopRef loop,
                 const PrimExpr &backedge_condition = PrimExpr()) {
    bool old = in_loop_body_;
    in_loop_body_ = true;
    const auto *attr = loop->body.template as<AttrStmtNode>();
    bool owned_scope =
        attr && (attr->attr_key == s_tir::attr::async_scope ||
                 attr->attr_key == s_tir::attr::async_commit_queue_scope);
    // A nested loop owns the backedge for all work it can issue.
    bool nested_loop = loop->body.template as<ForNode>() ||
                       loop->body.template as<WhileNode>();
    // Non-Seq bodies still need forward and backedge analysis across the whole
    // loop body.
    if (!nested_loop && !owned_scope &&
        !loop->body.template as<SeqStmtNode>() && ContainsAIULoad(loop->body)) {
      Array<Stmt> body = RewriteSeq({loop->body}, backedge_condition);
      loop.CopyOnWrite()->body =
          body.size() == 1 ? std::move(body[0]) : SeqStmt(body);
      in_loop_body_ = old;
      return loop;
    }
    if (backedge_condition.defined()) {
      if (const auto *body = loop->body.template as<SeqStmtNode>()) {
        Array<Stmt> rewritten = RewriteSeq(body->seq, backedge_condition);
        loop.CopyOnWrite()->body = SeqStmt(rewritten);
        in_loop_body_ = old;
        return loop;
      }
    }
    Stmt result = StmtExprMutator::VisitStmt_(loop.get());
    in_loop_body_ = old;
    return result;
  }

  Array<Stmt> RewriteSeq(const Array<Stmt> &input,
                         const PrimExpr &backedge_condition = PrimExpr()) {
    Array<Stmt> seq;
    for (const Stmt &s : input) {
      seq.push_back(VisitStmt(s));
    }

    struct SeqInfo {
      bool contains_aiu{false};
      bool is_container{false};
      bool is_async_scope{false};
      int new_group_count{0};
    };
    std::vector<SeqInfo> infos;
    infos.reserve(seq.size());
    for (const Stmt &stmt : seq) {
      infos.push_back(
          {ContainsAIULoad(stmt), IsAIUContainer(stmt), IsAsyncScope(stmt)});
    }

    // Left-to-right scan: track pending commit groups in FIFO order.
    // At each use point, compute the minimal wait<N> that guarantees all
    // needed groups have completed while allowing newer ones to stay in-flight.
    std::vector<bool> needs_commit(seq.size(), false);
    std::vector<int> needs_wait(seq.size(), -1);
    auto record_wait = [&](int i, int wait_count) {
      if (needs_wait[i] < 0 || wait_count < needs_wait[i]) {
        needs_wait[i] = wait_count;
      }
    };
    std::vector<PendingGroup> pending_groups;
    bool has_any_aiu = false;

    for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
      SeqInfo &info = infos[i];
      // An explicit standalone wait-all also retires tracked groups. Do not
      // apply this to a whole container: it can issue new groups after a wait.
      if (IsWaitAll(seq[i])) {
        pending_groups.clear();
      }
      if (!pending_groups.empty()) {
        // Child statements have already been transformed. An existing wait<0>
        // may cover incoming groups, but a reload (or a later wait) does not.
        // Only omit the entry wait when every path to a conflicting access
        // drains the incoming groups first. Keep backedge analysis separate.
        int newest_needed = -1;
        for (int g = 0; g < static_cast<int>(pending_groups.size()); ++g) {
          if (CheckIncomingGroup(seq[i], pending_groups[g]) ==
              IncomingState::kConflict) {
            newest_needed = g;
          }
        }
        if (newest_needed >= 0) {
          int wait_count =
              (wait_all_ || HasUnknownCount(pending_groups))
                  ? 0
                  : static_cast<int>(pending_groups.size()) - newest_needed - 1;
          record_wait(i, wait_count);
          if (wait_count == 0) {
            pending_groups.clear();
          } else {
            pending_groups.erase(pending_groups.begin(),
                                 pending_groups.begin() + newest_needed + 1);
          }
        }
      }
      if (info.is_container && info.contains_aiu) {
        // Incoming coverage and outgoing work are different generations.
        // A wait in the loop body can retire the former and then issue the
        // latter. Carry that outgoing may-state to subsequent consumers.
        PendingGroup outgoing;
        outgoing.unknown_count = true;
        for (const auto &group : pending_groups) {
          outgoing.MergeDestinations(group);
        }
        CollectOutgoing(seq[i], &outgoing);
        pending_groups.clear();
        if (outgoing.HasDestination()) {
          pending_groups.push_back(std::move(outgoing));
        }
        has_any_aiu = true;
      }
      if (info.contains_aiu && !info.is_container && !info.is_async_scope) {
        has_any_aiu = true;
        if (!ContainsCommitScope(seq[i])) {
          needs_commit[i] = true;
        }
        int previous_group_count = static_cast<int>(pending_groups.size());
        CollectAIUDstGroups(seq[i], &pending_groups);
        info.new_group_count =
            static_cast<int>(pending_groups.size()) - previous_group_count;
      }
    }

    if (!has_any_aiu) {
      return seq;
    }

    // While conditions are re-evaluated after the body but are outside its Seq.
    int backedge_condition_wait = -1;
    if (backedge_condition.defined() && !pending_groups.empty()) {
      int newest_needed = -1;
      for (int g = 0; g < static_cast<int>(pending_groups.size()); ++g) {
        if (UsesAnyVar(backedge_condition, pending_groups[g])) {
          newest_needed = g;
        }
      }
      if (newest_needed >= 0) {
        backedge_condition_wait =
            (wait_all_ || HasUnknownCount(pending_groups))
                ? 0
                : static_cast<int>(pending_groups.size()) - newest_needed - 1;
        if (backedge_condition_wait == 0) {
          pending_groups.clear();
        } else {
          pending_groups.erase(pending_groups.begin(),
                               pending_groups.begin() + newest_needed + 1);
        }
      }
    }

    // Wrap-around for loop-carried dependencies: pending groups at loop tail
    // are consumed at the beginning of the next iteration.
    // Account for new commits issued BEFORE the use point in the same
    // iteration: at runtime the async queue contains both the carried-over
    // groups (oldest) and the freshly committed groups, so wait<N> must reflect
    // the total.
    if (!pending_groups.empty() && in_loop_body_) {
      int new_commits_before = 0;
      bool unknown_count = HasUnknownCount(pending_groups);
      std::vector<bool> covered(pending_groups.size(), false);
      for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
        const SeqInfo &info = infos[i];
        int newest_needed = -1;
        for (int g = 0; g < static_cast<int>(pending_groups.size()); ++g) {
          if (!covered[g] && CheckIncomingGroup(seq[i], pending_groups[g]) ==
                                 IncomingState::kConflict) {
            newest_needed = g;
          }
        }
        if (newest_needed >= 0) {
          int wait_count = (wait_all_ || unknown_count)
                               ? 0
                               : static_cast<int>(pending_groups.size()) -
                                     newest_needed - 1 + new_commits_before;
          record_wait(i, wait_count);
          for (int g = 0; g <= newest_needed; ++g) {
            covered[g] = true;
          }
          if (needs_wait[i] == 0) {
            std::fill(covered.begin(), covered.end(), true);
          }
        }
        if (info.is_container && info.contains_aiu) {
          unknown_count = true;
        }
        // Count commit groups emitted before this point in the iteration.
        if (!wait_all_ && info.contains_aiu && !info.is_container &&
            !info.is_async_scope) {
          new_commits_before += info.new_group_count;
        }
      }
    }

    // Build result with commits and waits applied.
    Array<Stmt> new_seq;
    for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
      Stmt s = seq[i];
      if (needs_commit[i]) {
        s = InjectCommitInto(s);
      }
      if (needs_wait[i] >= 0) {
        s = MakeWait(s, needs_wait[i]);
      }
      new_seq.push_back(s);
    }
    if (backedge_condition_wait >= 0) {
      Stmt no_op = Evaluate(make_zero(DataType::Int(32)));
      new_seq.push_back(MakeWait(no_op, backedge_condition_wait));
    }

    return new_seq;
  }

private:
  const bool wait_all_;
  AIUPointerAliasMap pointer_aliases_;
  bool in_loop_body_ = false;

  bool IsAIUContainer(const Stmt &stmt) const {
    return stmt.as<ForNode>() || stmt.as<WhileNode>() ||
           stmt.as<SBlockRealizeNode>() || stmt.as<SBlockNode>();
  }

  bool HasUnknownCount(const std::vector<PendingGroup> &groups) const {
    return std::any_of(
        groups.begin(), groups.end(),
        [](const PendingGroup &group) { return group.unknown_count; });
  }

  // May-pending destinations at a container exit. Only a proven wait-all
  // kills state; branch outputs are unioned. This summary deliberately does
  // not pretend a loop/branch batch is one runtime commit group.
  void CollectOutgoing(const Stmt &stmt, PendingGroup *pending) {
    if (IsWaitAll(stmt)) {
      pending->ClearDestinations();
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &child : seq->seq) {
        CollectOutgoing(child, pending);
      }
      return;
    }
    if (const auto *branch = stmt.as<IfThenElseNode>()) {
      PendingGroup other = *pending;
      CollectOutgoing(branch->then_case, pending);
      if (branch->else_case.defined()) {
        CollectOutgoing(branch->else_case.value(), &other);
      }
      pending->MergeDestinations(other);
      return;
    }
    if (const auto *loop = stmt.as<ForNode>()) {
      const int64_t *extent = as_const_int(loop->extent);
      if (extent && *extent <= 0) {
        return;
      }
      PendingGroup incoming = *pending;
      CollectOutgoing(loop->body, pending);
      // This kill-all/gen transfer reaches a fixed point after one iteration.
      // A dynamic loop can also execute zero times and retain incoming work.
      if (!extent) {
        pending->MergeDestinations(incoming);
      }
      return;
    }
    if (const auto *loop = stmt.as<WhileNode>()) {
      PendingGroup incoming = *pending;
      CollectOutgoing(loop->body, pending);
      pending->MergeDestinations(incoming);
      return;
    }
    if (const auto *block = stmt.as<SBlockRealizeNode>()) {
      PendingGroup skipped = *pending;
      CollectOutgoing(block->block, pending);
      if (!is_one(block->predicate)) {
        pending->MergeDestinations(skipped);
      }
      return;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      if (block->init.defined()) {
        PendingGroup skipped = *pending;
        CollectOutgoing(block->init.value(), pending);
        // Reduction initialization need not execute on every realization.
        pending->MergeDestinations(skipped);
      }
      CollectOutgoing(block->body, pending);
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (attr->attr_key == s_tir::attr::async_scope) {
        return;
      }
      if (const auto *wait_all = MatchWaitAllScope(stmt)) {
        pending->ClearDestinations();
        CollectOutgoing(wait_all->body, pending);
        return;
      }
      if (attr->attr_key == s_tir::attr::async_commit_queue_scope) {
        CollectOutgoing(attr->body, pending);
        return;
      }
    }
    // Unknown scopes may issue work, but do not prove completion.
    std::vector<PendingGroup> groups;
    CollectAIUDstGroups(stmt, &groups);
    for (const auto &group : groups) {
      pending->MergeDestinations(group);
    }
  }

  enum class IncomingState { kPending, kDrained, kConflict };

  bool IsWaitAll(const Stmt &stmt) const {
    const auto *eval = stmt.as<EvaluateNode>();
    const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
    return call && call->op.same_as(builtin::ptx_wait_group()) &&
           call->args.size() == 1 && is_zero(call->args[0]);
  }

  // Track only groups committed before this statement, not new generations
  // issued inside it. Once a wait-all executes, those incoming groups are done.
  // Unrecognized constructs stay conservative; in particular pipeline-owned
  // scopes are opaque and wait<N> is not a proof of incoming-group completion.
  IncomingState CheckIncomingGroup(const Stmt &stmt,
                                   const PendingGroup &group) const {
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const Stmt &child : seq->seq) {
        auto state = CheckIncomingGroup(child, group);
        if (state != IncomingState::kPending) {
          return state;
        }
      }
      return IncomingState::kPending;
    }
    if (const auto *branch = stmt.as<IfThenElseNode>()) {
      if (UsesAnyVar(branch->condition, group)) {
        return IncomingState::kConflict;
      }
      auto then_state = CheckIncomingGroup(branch->then_case, group);
      auto else_state =
          branch->else_case.defined()
              ? CheckIncomingGroup(branch->else_case.value(), group)
              : IncomingState::kPending;
      if (then_state == IncomingState::kConflict ||
          else_state == IncomingState::kConflict) {
        return IncomingState::kConflict;
      }
      return then_state == IncomingState::kDrained &&
                     else_state == IncomingState::kDrained
                 ? IncomingState::kDrained
                 : IncomingState::kPending;
    }
    if (const auto *loop = stmt.as<ForNode>()) {
      if (UsesAnyVar(loop->min, group) || UsesAnyVar(loop->extent, group)) {
        return IncomingState::kConflict;
      }
      auto state = CheckIncomingGroup(loop->body, group);
      const auto *extent = loop->extent.as<IntImmNode>();
      // A wait in a possibly zero-trip loop cannot protect a later statement.
      if (state == IncomingState::kDrained && !(extent && extent->value > 0)) {
        return IncomingState::kPending;
      }
      return state;
    }
    if (const auto *loop = stmt.as<WhileNode>()) {
      if (UsesAnyVar(loop->condition, group)) {
        return IncomingState::kConflict;
      }
      auto state = CheckIncomingGroup(loop->body, group);
      return state == IncomingState::kDrained ? IncomingState::kPending : state;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (MatchWaitAllScope(stmt)) {
        return IncomingState::kDrained;
      }
      if (attr->attr_key == s_tir::attr::async_commit_queue_scope) {
        return CheckIncomingGroup(attr->body, group);
      }
      if (attr->attr_key != s_tir::attr::async_scope &&
          CheckIncomingGroup(attr->body, group) == IncomingState::kConflict) {
        return IncomingState::kConflict;
      }
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      if (UsesAnyVar(realize->predicate, group) ||
          CheckIncomingGroup(realize->block, group) ==
              IncomingState::kConflict) {
        return IncomingState::kConflict;
      }
      for (const PrimExpr &value : realize->iter_values) {
        if (UsesAnyVar(value, group)) {
          return IncomingState::kConflict;
        }
      }
      return IncomingState::kPending;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      if (block->init.defined() &&
          CheckIncomingGroup(block->init.value(), group) ==
              IncomingState::kConflict) {
        return IncomingState::kConflict;
      }
      return CheckIncomingGroup(block->body, group) == IncomingState::kConflict
                 ? IncomingState::kConflict
                 : IncomingState::kPending;
    }
    if (IsWaitAll(stmt)) {
      return IncomingState::kDrained;
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      const auto *call = eval->value.as<CallNode>();
      // Synchronous releases may let other threads consume pending
      // destinations.
      if (call && (call->op.same_as(builtin::tvm_storage_sync()) ||
                   call->op.same_as(builtin::ptx_arrive_barrier()) ||
                   call->op.same_as(tl::named_barrier_arrive()) ||
                   call->op.same_as(tl::ptx_arrive_cluster_barrier()) ||
                   call->op.same_as(builtin::ptx_arrive_barrier_expect_tx()))) {
        return IncomingState::kConflict;
      }
    }
    return UsesAnyVar(stmt, group) ? IncomingState::kConflict
                                   : IncomingState::kPending;
  }

  struct ResolvedAIUDestination {
    const VarNode *data = nullptr;
    bool unknown = false;
  };

  ResolvedAIUDestination ResolveAIUDestination(PrimExpr destination) const {
    std::unordered_set<const VarNode *> visited;
    while (true) {
      if (const auto *let = destination.as<LetNode>()) {
        destination = let->body;
        continue;
      }
      const auto *var = destination.as<VarNode>();
      if (var == nullptr) {
        break;
      }
      if (!visited.insert(var).second) {
        return {nullptr, true};
      }
      auto it = pointer_aliases_.find(var);
      if (it == pointer_aliases_.end()) {
        break;
      }
      if (!it->second.defined()) {
        return {nullptr, true};
      }
      destination = it->second;
    }
    if (const auto *access = destination.as<CallNode>()) {
      if (access->op.same_as(builtin::tvm_access_ptr()) &&
          access->args.size() > 1) {
        if (const auto *var = access->args[1].as<VarNode>()) {
          return {var, false};
        }
      }
    }
    return {nullptr, true};
  }

  /*!
   * \brief Collect groups in program order, respecting commit scopes.
   * Mutually exclusive branches form one destination batch. In functions with
   * conditional AIU loads, wait<0> avoids relying on path-dependent group
   * counts. Destinations are extracted from tvm_access_ptr's buffer-data
   * argument.
   */
  void CollectAIUDstGroups(const Stmt &stmt,
                           std::vector<PendingGroup> *groups) {
    if (const auto *branch = stmt.as<IfThenElseNode>()) {
      std::vector<PendingGroup> then_groups, else_groups;
      CollectAIUDstGroups(branch->then_case, &then_groups);
      if (branch->else_case.defined()) {
        CollectAIUDstGroups(branch->else_case.value(), &else_groups);
      }
      PendingGroup batch;
      for (const auto &group : then_groups) {
        batch.MergeDestinations(group);
      }
      for (const auto &group : else_groups) {
        batch.MergeDestinations(group);
      }
      if (batch.HasDestination()) {
        groups->push_back(std::move(batch));
      }
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &child : seq->seq) {
        CollectAIUDstGroups(child, groups);
      }
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (attr->attr_key == s_tir::attr::async_scope) {
        return;
      }
      std::vector<PendingGroup> body_groups;
      CollectAIUDstGroups(attr->body, &body_groups);
      if (attr->attr_key == s_tir::attr::async_commit_queue_scope) {
        PendingGroup group;
        for (const auto &body_group : body_groups) {
          group.MergeDestinations(body_group);
        }
        if (group.HasDestination()) {
          groups->push_back(std::move(group));
        }
      } else {
        groups->insert(groups->end(), body_groups.begin(), body_groups.end());
      }
      return;
    }
    for (const Call &call : CompilerAIULoadCollector().Collect(stmt)) {
      PendingGroup group;
      if (!call->args.empty()) {
        ResolvedAIUDestination destination =
            ResolveAIUDestination(call->args[0]);
        if (destination.data != nullptr) {
          group.dst_vars.insert(destination.data);
        } else {
          group.unknown_destination = true;
        }
      } else {
        group.unknown_destination = true;
      }
      groups->push_back(std::move(group));
    }
  }

  /*!
   * \brief Check if a statement uses any buffer whose data Var is in the set.
   * Checks BufferLoad, BufferStore, and tvm_access_ptr references.
   */
  bool UsesAnyVar(const ObjectRef &stmt, const PendingGroup &group) const {
    if (group.unknown_destination) {
      return true;
    }
    bool found = false;
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (found)
        return;
      if (auto *load = node.as<BufferLoadNode>()) {
        if (group.dst_vars.count(load->buffer->data.get())) {
          found = true;
        }
      } else if (auto *store = node.as<BufferStoreNode>()) {
        if (group.dst_vars.count(store->buffer->data.get())) {
          found = true;
        }
      } else if (auto *call = node.as<CallNode>()) {
        // tvm_access_ptr(type, buffer_data, offset, extent, mask)
        if (call->op.same_as(builtin::tvm_access_ptr()) &&
            call->args.size() > 1) {
          if (auto *var = call->args[1].as<VarNode>()) {
            if (group.dst_vars.count(var)) {
              found = true;
            }
          }
        }
      } else if (auto *var = node.as<VarNode>()) {
        if (pointer_aliases_.count(var)) {
          ResolvedAIUDestination destination =
              ResolveAIUDestination(GetRef<Var>(var));
          if (destination.unknown || (destination.data != nullptr &&
                                      group.dst_vars.count(destination.data))) {
            found = true;
          }
        }
      }
    });
    return found;
  }

  /*!
   * \brief Inject commit into a statement containing aiu_load.
   * For IfThenElse: push commit into branches to avoid phantom commits.
   * For other stmts: wrap with commit scope.
   */
  Stmt InjectCommitInto(const Stmt &stmt) {
    if (IsAsyncScope(stmt)) {
      return stmt;
    }
    if (auto *if_node = stmt.as<IfThenElseNode>()) {
      Stmt then_branch = if_node->then_case;
      if (ContainsAIULoad(then_branch) && !ContainsCommitScope(then_branch)) {
        then_branch = InjectCommitInto(then_branch);
      }
      Optional<Stmt> else_branch = if_node->else_case;
      if (else_branch && ContainsAIULoad(else_branch.value()) &&
          !ContainsCommitScope(else_branch.value())) {
        else_branch = InjectCommitInto(else_branch.value());
      }
      return IfThenElse(if_node->condition, then_branch, else_branch);
    }
    // Default: wrap the whole statement with commit
    return MakeCommit(stmt);
  }
};

using namespace tirx::transform;

tvm::transform::Pass InjectAIUSyncBarrier() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    auto *n = f.CopyOnWrite();
    // Conditional loads can issue different numbers of groups on each path.
    // Keep precise waits for straight-line loads; otherwise drain the queue at
    // every compiler-managed wait without counting commits across branches.
    bool wait_all = !CompilerAIULoadCollector(/*conditional_only=*/true)
                         .Collect(n->body)
                         .empty();
    AIUPointerAliasMap pointer_aliases =
        AIUPointerAliasCollector::Collect(n->body);
    n->body =
        AIUSyncBarrierInjector(wait_all, std::move(pointer_aliases))(n->body);
    // Only lower annotations to Call nodes when this pass actually inserted
    // commit scopes (stage=0 path). For stage>0, InjectSoftwarePipeline already
    // lowered its own annotations internally.
    if (ContainsCommitScope(n->body)) {
      n->body = software_pipeline::LowerAsyncCommitWaitAttrs(n->body);
    }
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.InjectAIUSyncBarrier", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.transform.InjectAIUSyncBarrier",
                        InjectAIUSyncBarrier);
}

} // namespace tl
} // namespace tvm
