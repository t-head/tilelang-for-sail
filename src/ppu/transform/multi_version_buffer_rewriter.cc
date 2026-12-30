/*!
 * \file multi_version_buffer_rewriter.cc
 * \brief Producer-destination multi-versioning for PPU warp specialization.
 */

#include "./multi_version_buffer_rewriter.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/s_tir/analysis.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "transform/common/pipeline_utils.h"
#include "ws_analysis.h"

namespace tvm {
namespace tl {
namespace ppu {

using namespace tirx;
using namespace ffi;

namespace {

bool ShapesEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                 arith::Analyzer *analyzer) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!analyzer->CanProveEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

bool HasCompactRowMajorStrides(const Buffer &buffer) {
  if (buffer->strides.empty()) {
    return true;
  }
  if (buffer->shape.empty() || buffer->strides.size() != buffer->shape.size()) {
    return false;
  }
  arith::Analyzer analyzer;
  PrimExpr expected = make_const(buffer->strides.back().dtype(), 1);
  for (size_t i = buffer->shape.size(); i-- > 0;) {
    if (!analyzer.CanProveEqual(buffer->strides[i], expected)) {
      return false;
    }
    if (i != 0) {
      expected = buffer->strides[i] *
                 tvm::cast(buffer->strides[i].dtype(), buffer->shape[i]);
    }
  }
  return true;
}

Layout ExpandAnnotatedLayoutForMultiVersionedBuffer(const Layout &layout,
                                                    const Buffer &old_buffer,
                                                    const Buffer &new_buffer) {
  if (!layout.defined() ||
      new_buffer->shape.size() <= old_buffer->shape.size()) {
    return Layout();
  }

  arith::Analyzer analyzer;
  if (!ShapesEqual(layout->InputShape(), old_buffer->shape, &analyzer)) {
    return Layout();
  }

  size_t leading_ndim = new_buffer->shape.size() - old_buffer->shape.size();
  Array<PrimExpr> leading_shape;
  Array<PrimExpr> trailing_shape;
  for (size_t i = 0; i < leading_ndim; ++i) {
    leading_shape.push_back(new_buffer->shape[i]);
  }
  for (size_t i = 0; i < old_buffer->shape.size(); ++i) {
    trailing_shape.push_back(new_buffer->shape[leading_ndim + i]);
  }
  if (!ShapesEqual(trailing_shape, old_buffer->shape, &analyzer)) {
    return Layout();
  }
  return layout->Expand(leading_shape);
}

bool UpdateExpandedLayoutMapForRemappedAllocs(
    const std::vector<std::pair<Buffer, Buffer>> &remapped_allocs,
    Map<String, Any> *annotations, bool *valid) {
  if (remapped_allocs.empty() || !annotations->count(attr::kLayoutMap)) {
    return false;
  }
  auto layout_map_ref = annotations->Get(attr::kLayoutMap);
  if (!layout_map_ref.has_value()) {
    return false;
  }
  auto layout_map = layout_map_ref.value().as<Map<Var, Layout>>();
  if (!layout_map.has_value()) {
    *valid = false;
    return false;
  }

  Map<Var, Layout> updated_layout_map = layout_map.value();
  std::unordered_set<const VarNode *> visited;
  bool changed = false;
  for (const auto &[old_buffer, new_buffer] : remapped_allocs) {
    if (!visited.insert(old_buffer->data.get()).second ||
        !updated_layout_map.count(old_buffer->data)) {
      continue;
    }
    Layout layout = updated_layout_map[old_buffer->data];
    Layout expanded = ExpandAnnotatedLayoutForMultiVersionedBuffer(
        layout, old_buffer, new_buffer);
    if (!expanded.defined()) {
      *valid = false;
      continue;
    }
    updated_layout_map.Set(old_buffer->data, expanded);
    changed = true;
  }
  if (changed) {
    annotations->Set(attr::kLayoutMap, updated_layout_map);
  }
  return changed;
}

using BufferIdentityMap =
    std::unordered_map<const VarNode *, std::unordered_set<const BufferNode *>>;

class BufferIdentityCollector : public StmtExprVisitor {
public:
  static BufferIdentityMap Collect(const PrimFunc &f) {
    BufferIdentityCollector collector;
    for (const auto &[_, buffer] : f->buffer_map) {
      collector.Record(buffer);
    }
    collector(f->body);
    return std::move(collector.identities_);
  }

private:
  void Record(const Buffer &buffer) {
    identities_[buffer->data.get()].insert(buffer.get());
  }

  void VisitBufferDef(const Buffer &buffer, bool alloc_data) final {
    Record(buffer);
    StmtExprVisitor::VisitBufferDef(buffer, alloc_data);
  }

  void VisitBufferUse(const Buffer &buffer) final {
    Record(buffer);
    StmtExprVisitor::VisitBufferUse(buffer);
  }

  BufferIdentityMap identities_;
};

class MultiVersionBufferRewriter : public StmtExprMutator {
public:
  static bool Substitute(PrimFunc *f) {
    MultiVersionBufferRewriter rewriter;
    rewriter.buffer_identities_ = BufferIdentityCollector::Collect(*f);
    rewriter.buffer_lca_ = DetectBufferAccessLCA(*f);
    for (const auto &[buffer, _] : rewriter.buffer_lca_) {
      rewriter.buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    PrimFunc result = *f;
    result.CopyOnWrite()->body = rewriter(result->body);
    *f = std::move(result);
    return rewriter.valid_;
  }

private:
  Array<Stmt> GetPipelineTopLevelStmts(const Stmt &pipeline_body) const {
    Stmt current = pipeline_body;
    while (true) {
      if (const auto *realize = current.as<SBlockRealizeNode>()) {
        current = realize->block->body;
        continue;
      }
      if (const auto *block = current.as<SBlockNode>()) {
        current = block->body;
        continue;
      }
      break;
    }
    Array<Stmt> statements;
    FlattenPPUWSSeqStmt(current, &statements);
    return statements;
  }

  Array<Buffer> CollectScopedBuffers() const {
    Array<Buffer> scoped_buffers;
    std::unordered_set<const BufferNode *> seen;
    for (const auto &[buffer, stmt] : buffer_lca_) {
      if (!stmt.defined()) {
        continue;
      }
      const StmtNode *lca = stmt.value().get();
      bool in_scope = false;
      for (const StmtNode *ancestor : stmt_stack_) {
        if (ancestor == lca) {
          in_scope = true;
          break;
        }
      }
      if (!in_scope || !IsSharedBuffer(buffer)) {
        continue;
      }
      if (seen.insert(buffer.get()).second) {
        scoped_buffers.push_back(buffer);
      }
    }
    for (auto it = stmt_stack_.rbegin(); it != stmt_stack_.rend(); ++it) {
      if (!(*it)->IsInstance<SBlockNode>()) {
        continue;
      }
      const auto *block = static_cast<const SBlockNode *>(*it);
      auto map_it = block_alloc_buffers_.find(block);
      const Array<Buffer> &buffers = map_it != block_alloc_buffers_.end()
                                         ? map_it->second
                                         : block->alloc_buffers;
      for (const Buffer &buffer : buffers) {
        if (IsSharedBuffer(buffer) && seen.insert(buffer.get()).second) {
          scoped_buffers.push_back(buffer);
        }
      }
    }
    return scoped_buffers;
  }

  Array<Buffer> SelectVersionedBuffers(const Stmt &pipeline_body,
                                       int num_stages) {
    Array<Buffer> versioned_buffers;
    if (num_stages <= 1) {
      return versioned_buffers;
    }
    Array<Buffer> scoped_buffers = CollectScopedBuffers();
    std::unordered_set<const VarNode *> selected;
    for (const Stmt &stmt : GetPipelineTopLevelStmts(pipeline_body)) {
      const auto *eval = stmt.as<EvaluateNode>();
      if (eval == nullptr) {
        continue;
      }
      const auto *call = eval->value.as<CallNode>();
      if (call == nullptr) {
        continue;
      }
      auto tile_op = ParseOperator(GetRef<Call>(call));
      const auto *copy = tile_op.as<CopyNode>();
      if (copy == nullptr || !IsGlobalBuffer(copy->src) ||
          !IsSharedBuffer(copy->dst) ||
          !selected.insert(copy->dst->data.get()).second) {
        continue;
      }
      auto identities = buffer_identities_.find(copy->dst->data.get());
      // Distinct views require view-specific stage indexing and layout updates.
      if (identities != buffer_identities_.end() &&
          identities->second.size() > 1) {
        valid_ = false;
        continue;
      }
      bool found_allocation = false;
      for (const Buffer &buffer : scoped_buffers) {
        if (buffer->data.same_as(copy->dst->data)) {
          if (HasCompactRowMajorStrides(buffer)) {
            versioned_buffers.push_back(buffer);
          } else {
            valid_ = false;
          }
          found_allocation = true;
          break;
        }
      }
      if (!found_allocation) {
        valid_ = false;
      }
    }
    return versioned_buffers;
  }

  static Buffer RewriteAllocBuffer(const Buffer &buffer, int num_versions) {
    ObjectPtr<BufferNode> new_buffer = make_object<BufferNode>(*(buffer.get()));
    new_buffer->shape.insert(new_buffer->shape.begin(), PrimExpr(num_versions));
    if (!new_buffer->strides.empty()) {
      ICHECK(new_buffer->strides.size() + 1 == new_buffer->shape.size());
      DataType stride_dtype = new_buffer->shape[1].dtype();
      PrimExpr stride_0 = tvm::cast(stride_dtype, new_buffer->strides[0]) *
                          new_buffer->shape[1];
      new_buffer->strides.insert(new_buffer->strides.begin(), stride_0);
    }
    return Buffer(new_buffer);
  }

  void EnsureVersionedBuffers(const Array<Buffer> &versioned_buffers,
                              int num_stages) {
    for (const Buffer &buffer : versioned_buffers) {
      if (buffer_remap_.count(buffer)) {
        continue;
      }
      Buffer new_buffer = RewriteAllocBuffer(buffer, num_stages);
      buffer_remap_.Set(buffer, new_buffer);
      if (!buffer_data_to_buffer_.count(buffer->data)) {
        buffer_data_to_buffer_.Set(buffer->data, buffer);
      }
    }
  }

  Stmt VisitStmt_(const SBlockRealizeNode *op) final {
    SBlockRealize block_realize =
        Downcast<SBlockRealize>(StmtExprMutator::VisitStmt_(op));
    SBlock block = block_realize->block;
    Array<Buffer> alloc_buffers;
    std::vector<std::pair<Buffer, Buffer>> remapped_allocs;
    for (const Buffer &buffer : block->alloc_buffers) {
      if (buffer_remap_.count(buffer)) {
        Buffer new_buffer = buffer_remap_[buffer];
        alloc_buffers.push_back(new_buffer);
        remapped_allocs.emplace_back(buffer, new_buffer);
      } else {
        alloc_buffers.push_back(buffer);
      }
    }
    block.CopyOnWrite()->alloc_buffers = std::move(alloc_buffers);
    if (!remapped_allocs.empty()) {
      auto annotations = block->annotations;
      if (UpdateExpandedLayoutMapForRemappedAllocs(remapped_allocs,
                                                   &annotations, &valid_)) {
        block.CopyOnWrite()->annotations = std::move(annotations);
      }
    }
    block_alloc_buffers_[op->block.get()] = block->alloc_buffers;
    block_realize.CopyOnWrite()->block = block;
    return block_realize;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    stmt_stack_.push_back(op);
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    stmt_stack_.pop_back();
    return stmt;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    stmt_stack_.push_back(op);
    Stmt body = VisitStmt(op->body);
    stmt_stack_.pop_back();
    return AttrStmt(op->node, op->attr_key, op->value, body, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    auto num_stages_anno = op->annotations.Get("num_stages");
    if (!num_stages_anno.has_value()) {
      return StmtExprMutator::VisitStmt_(op);
    }
    const auto *num_stages = num_stages_anno.value().as<IntImmNode>();
    if (num_stages == nullptr) {
      return StmtExprMutator::VisitStmt_(op);
    }

    EnsureVersionedBuffers(SelectVersionedBuffers(op->body, num_stages->value),
                           num_stages->value);
    PrimExpr old_version_index = version_index_;
    PrimExpr linear_index = op->loop_var - op->min;
    PrimExpr stages = make_const(linear_index.dtype(), num_stages->value);
    PrimExpr stage_index =
        tvm::cast(DataType::Int(32), FloorMod(linear_index, stages));
    version_index_ = Call(DataType::Int(32), mvb_stage_index(), {stage_index});
    For result = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    version_index_ = old_version_index;
    return result;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    BufferLoad load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto it = buffer_remap_.find(load->buffer);
    if (it == buffer_remap_.end()) {
      return load;
    }
    if (!version_index_.defined()) {
      valid_ = false;
      return load;
    }
    auto *node = load.CopyOnWrite();
    node->buffer = (*it).second;
    node->indices.insert(node->indices.begin(), version_index_);
    return load;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    BufferStore store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    auto it = buffer_remap_.find(store->buffer);
    if (it == buffer_remap_.end()) {
      return store;
    }
    if (!version_index_.defined()) {
      valid_ = false;
      return store;
    }
    auto *node = store.CopyOnWrite();
    node->buffer = (*it).second;
    node->indices.insert(node->indices.begin(), version_index_);
    return store;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (call->op.same_as(builtin::tvm_access_ptr())) {
      return RewriteBufferAccess(call);
    }
    if (call->op.same_as(region()) && call->args.size() >= 2) {
      if (auto load = call->args[0].as<BufferLoadNode>()) {
        size_t num_extents = call->args.size() - 2;
        if (load->indices.size() == num_extents + 1) {
          Array<PrimExpr> new_args;
          new_args.push_back(call->args[0]);
          new_args.push_back(call->args[1]);
          new_args.push_back(IntImm(DataType::Int(32), 1));
          for (size_t i = 2; i < call->args.size(); ++i) {
            new_args.push_back(call->args[i]);
          }
          return Call(call->dtype, call->op, new_args, call->annotations,
                      call->span);
        }
      }
    }
    return call;
  }

  PrimExpr RewriteBufferAccess(const Call &call) {
    auto product = [](const Array<PrimExpr> &input, DataType dtype) {
      PrimExpr result = make_const(dtype, 1);
      for (const PrimExpr &expr : input) {
        result = result * tvm::cast(dtype, expr);
      }
      return result;
    };
    Array<PrimExpr> new_args = call->args;
    Var buffer_var = Downcast<Var>(call->args[1]);
    if (!buffer_data_to_buffer_.count(buffer_var)) {
      return call;
    }
    const Buffer &buffer = buffer_data_to_buffer_[buffer_var];
    auto it = buffer_remap_.find(buffer);
    if (it == buffer_remap_.end()) {
      return call;
    }
    if (!version_index_.defined()) {
      valid_ = false;
      return call;
    }
    const Buffer &new_buffer = (*it).second;
    const PrimExpr &old_index = call->args[2];
    PrimExpr offset =
        new_buffer->strides.empty()
            ? product(buffer->shape, old_index.dtype())
            : tvm::cast(old_index.dtype(), new_buffer->strides[0]);
    new_args.Set(2, old_index +
                        tvm::cast(old_index.dtype(), version_index_) * offset);
    return Call(call->dtype, call->op, new_args, call->annotations, call->span);
  }

  PrimExpr version_index_;
  bool valid_{true};
  BufferIdentityMap buffer_identities_;
  std::vector<const StmtNode *> stmt_stack_;
  Map<Var, Buffer> buffer_data_to_buffer_;
  Map<Buffer, Optional<Stmt>> buffer_lca_;
  Map<Buffer, Buffer> buffer_remap_;
  std::unordered_map<const SBlockNode *, Array<Buffer>> block_alloc_buffers_;
};

} // namespace

bool ApplyPPUWSMultiVersionBufferRewriter(PrimFunc *f) {
  ICHECK(f != nullptr);
  return MultiVersionBufferRewriter::Substitute(f);
}

} // namespace ppu
} // namespace tl
} // namespace tvm
