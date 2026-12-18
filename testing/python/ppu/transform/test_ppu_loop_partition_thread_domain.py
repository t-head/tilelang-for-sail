"""Regression tests for PartitionLoop thread input-domain guards on PPU.

When a fragment spans fewer threads than the enclosing CTA (e.g. a 128-thread
fragment inside a 256-thread block), its inverse layout is only defined over
[0, ThreadExtent()). Without an explicit thread-domain guard, out-of-domain
threads can alias back into valid output coordinates through FloorDiv/FloorMod
terms in the inverse expression (producing leaky non-warp-uniform guards such
as `((tx >> 7) + (tx & 3)) < 4` instead of `tx < 128`).
"""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tvm import IRModule, arith, tirx
from tvm.tirx import stmt_functor


def _find_thread_x_var(func: tirx.PrimFunc) -> tirx.Var:
    found = []

    def visit(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent":
            iv = node.node
            if getattr(iv, "thread_tag", None) == "threadIdx.x":
                found.append(iv.var)

    stmt_functor.post_order_visit(func.body, visit)
    assert found, f"No threadIdx.x binding found in:\n{func.script()}"
    return found[0]


def _collect_guarded_calls(stmt: tirx.Stmt, match_call):
    """Collect (call_node, enclosing_conditions) pairs for matching tirx.Call nodes."""
    results = []

    def scan_expr(expr, conds):
        def visit(node):
            if isinstance(node, tirx.Call) and match_call(node):
                results.append((node, list(conds)))

        stmt_functor.post_order_visit(expr, visit)

    def walk(node, conds):
        if node is None:
            return
        if isinstance(node, tirx.IfThenElse):
            walk(node.then_case, conds + [node.condition])
            if node.else_case is not None:
                walk(node.else_case, conds + [tirx.Not(node.condition)])
        elif isinstance(node, tirx.SeqStmt):
            for s in node.seq:
                walk(s, conds)
        elif isinstance(node, tirx.SBlockRealize):
            walk(node.block, conds)
        elif isinstance(node, tirx.SBlock):
            if node.init is not None:
                walk(node.init, conds)
            walk(node.body, conds)
        elif isinstance(node, tirx.BufferStore):
            scan_expr(node.value, conds)
            for idx in node.indices:
                scan_expr(idx, conds)
        elif isinstance(node, (tirx.Evaluate, tirx.Bind)):
            scan_expr(node.value, conds)
        elif hasattr(node, "body"):
            walk(node.body, conds)

    walk(stmt, [])
    return results


def _unwrap_uniform_hints(expr):
    """Unwrap value-preserving PPU uniform-register hints for constant evaluation."""

    def rewrite_call(node):
        if isinstance(node, tirx.Call) and node.op.name == "tl.ppu_to_uniform_b32" and len(node.args) == 1:
            return node.args[0]
        return None

    return stmt_functor.ir_transform(tirx.Evaluate(expr), None, rewrite_call, ["tirx.Call"]).value


def _admitted_threads(conds, thread_var: tirx.Var, cta_threads: int) -> list[int]:
    """Evaluate a stack of enclosing IfThenElse conditions for every tx in [0, cta_threads)."""
    analyzer = arith.Analyzer()
    unwrapped_conds = [_unwrap_uniform_hints(cond) for cond in conds]
    admitted = []
    for tx in range(cta_threads):
        val_map = {thread_var: tirx.IntImm(thread_var.dtype, tx)}
        ok = True
        for cond in unwrapped_conds:
            evaluated = analyzer.simplify(stmt_functor.substitute(cond, val_map))
            if not isinstance(evaluated, tirx.IntImm):
                raise AssertionError(f"Enclosing guard {cond} did not evaluate to a constant for tx={tx}: got {evaluated}")
            if int(evaluated.value) == 0:
                ok = False
                break
        if ok:
            admitted.append(tx)
    return admitted


def _make_partial_128_in_256_reduce_kernel(op="max"):
    """128-thread MMA-style fragment reduced inside a 256-thread CTA.

    The reducer layout maps (i, rep) -> (rep % 2) * 64 + (i // 16) * 32 +
    (i % 8) * 4 + rep // 2 over threads [0, 128), whose inverse replicate map
    is (tx % 4) * 2 + (tx // 64). Without guarding tx < 128, checking rep < 8
    alone simplifies to ((tx >> 7) + (tx & 3)) < 4, leaking 96 out-of-domain
    threads from [128, 255] into NamedBarrier<128> and warp shuffles.
    """

    @T.prim_func
    def kernel(
        x: T.Tensor((32, 32), "float32"),
        out: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(1, threads=256):
            src = T.alloc_fragment((32, 32), "float32")
            dst = T.alloc_fragment((32,), "float32")
            T.annotate_layout(
                {
                    src: T.Fragment(
                        (32, 32),
                        forward_fn=lambda i, j: (
                            (j // 16) * 64 + (i // 16) * 32 + (i % 8) * 4 + (j % 8) // 2,
                            ((j % 16) // 8) * 4 + ((i % 16) // 8) * 2 + (j % 2),
                        ),
                    ),
                    dst: T.Fragment(
                        (32,),
                        forward_fn=lambda i, rep: (
                            (rep % 2) * 64 + (i // 16) * 32 + (i % 8) * 4 + rep // 2,
                            (i % 16) // 8,
                        ),
                        replicate=8,
                    ),
                }
            )
            for i, j in T.Parallel(32, 32):
                src[i, j] = x[i, j]
            if op == "max":
                T.reduce_max(src, dst, dim=1, clear=True)
            else:
                T.reduce_sum(src, dst, dim=1, clear=True)
            for i in T.Parallel(32):
                out[i] = dst[i]

    return kernel


def _make_partial_128_in_256_atomic_kernel():
    """128-thread fragment Parallel loop with side effects inside a 256-thread CTA."""

    @T.prim_func
    def kernel(
        counts: T.Tensor((32,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            dst = T.alloc_fragment((32,), "int32")
            T.annotate_layout(
                {
                    dst: T.Fragment(
                        (32,),
                        forward_fn=lambda i, rep: (
                            (rep % 2) * 64 + (i // 16) * 32 + (i % 8) * 4 + rep // 2,
                            (i % 16) // 8,
                        ),
                        replicate=8,
                    ),
                }
            )
            for i in T.Parallel(32):
                dst[i] = 1
                T.atomic_add(counts[i], dst[i])

    return kernel


def _strip_parallel_loop_predicates(mod: IRModule) -> tuple[IRModule, int]:
    """Remove `parallel_loop_predicate` annotations so LowerTileOp exercises PartitionLoop alone."""
    stripped = 0

    def rewrite_for(node):
        nonlocal stripped
        if "parallel_loop_predicate" in node.annotations:
            stripped += 1
            new_ann = {k: v for k, v in node.annotations.items() if k != "parallel_loop_predicate"}
            return tirx.For(
                node.loop_var,
                node.min,
                node.extent,
                node.kind,
                node.body,
                node.thread_binding,
                new_ann,
                node.step,
            )
        return None

    new_funcs = {}
    for gv, func in mod.functions.items():
        if isinstance(func, tirx.PrimFunc):
            new_body = stmt_functor.ir_transform(func.body, None, rewrite_for, ["tirx.For"])
            new_funcs[gv] = func.with_body(new_body)
        else:
            new_funcs[gv] = func
    return IRModule(new_funcs), stripped


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op", ["max", "sum"])
def test_partial_128_in_256_reduce_exact_guard_and_runtime(op):
    target = tilelang.backend.target.determine_target("ppu", return_object=True)
    prog = _make_partial_128_in_256_reduce_kernel(op)
    with target:
        artifact = tilelang.lower(prog, target=target)

    # Inspect the lowered device IR directly and verify every AllReduce call
    # is enclosed by an IfThenElse guard admitting *exactly* threads [0, 128).
    device_funcs = [f for f in artifact.device_mod.functions.values() if isinstance(f, tirx.PrimFunc)]
    assert len(device_funcs) == 1
    device_func = device_funcs[0]
    tx_var = _find_thread_x_var(device_func)

    allreduce_calls = _collect_guarded_calls(
        device_func.body,
        lambda c: c.op.name == "tirx.call_extern" and len(c.args) > 0 and "tl::AllReduce" in str(c.args[0]),
    )
    assert allreduce_calls, f"No tl::AllReduce call found in lowered IR:\n{device_func.script()}"
    assert any("tl::NamedBarrier<128>" in str(call.args[0]) for call, _ in allreduce_calls), [
        str(call.args[0]) for call, _ in allreduce_calls
    ]
    for _, conds in allreduce_calls:
        assert conds, f"tl::AllReduce call is unguarded in lowered IR:\n{device_func.script()}"
        admitted = _admitted_threads(conds, tx_var, cta_threads=256)
        assert admitted == list(range(128)), (
            f"AllReduce guard admitted {len(admitted)} threads instead of [0, 128): "
            f"conds={conds}, extra={sorted(set(admitted) - set(range(128)))[:8]}"
        )

    compiled = tilelang.compile(prog, out_idx=-1, target="ppu", execution_backend="tvm_ffi")
    src = compiled.get_kernel_source()
    assert ">> 7" not in src, "\n".join(line for line in src.splitlines() if ">> 7" in line)
    assert "tl::NamedBarrier<128>" in src, "\n".join(line for line in src.splitlines() if "AllReduce" in line)

    torch.manual_seed(0)
    x = torch.randn((32, 32), dtype=torch.float32, device="cuda")
    actual = compiled(x)
    torch.cuda.synchronize()
    expected = x.amax(dim=1) if op == "max" else x.sum(dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@tilelang.testing.requires_ppu
def test_partial_128_in_256_partition_loop_excludes_out_of_domain_threads():
    """Isolate PartitionLoop without ParallelOp's outer `parallel_loop_predicate`.

    LayoutInference independently attaches `parallel_loop_predicate = tx < 128`
    to T.Parallel loops (`src/op/parallel.cc`). Stripping that outer predicate
    before LowerTileOp forces PartitionLoop's own inverse thread-domain guard to
    carry the protection; without the PartitionLoop fix, 224 threads pass.
    """
    target = tilelang.backend.target.determine_target("ppu", return_object=True)
    prog = _make_partial_128_in_256_atomic_kernel()
    mod = IRModule({"main": prog})
    with target:
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=True, default_threads=128)(mod)
        mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
        mod = tilelang.transform.LegalizeNegativeIndex()(mod)
        mod = tilelang.transform.Simplify()(mod)
        mod = tilelang.ppu.transform.LayoutInference()(mod)
        mod, stripped = _strip_parallel_loop_predicates(mod)
        assert stripped == 1, f"Expected LayoutInference to attach 1 parallel_loop_predicate, stripped {stripped}"
        mod = tilelang.ppu.transform.LowerTileOp()(mod)
        mod = tilelang.transform.Simplify()(mod)

    lowered_func = mod["main"]
    tx_var = _find_thread_x_var(lowered_func)
    atomic_calls = _collect_guarded_calls(
        lowered_func.body,
        lambda c: "atomic_add" in c.op.name or (c.op.name == "tirx.call_extern" and "AtomicAdd" in str(c.args[0])),
    )
    assert atomic_calls, f"No atomic_add call found in lowered IR:\n{lowered_func.script()}"
    for _, conds in atomic_calls:
        assert conds, f"atomic_add is unguarded after PartitionLoop:\n{lowered_func.script()}"
        admitted = _admitted_threads(conds, tx_var, cta_threads=256)
        assert admitted == list(range(128)), (
            f"PartitionLoop guard admitted {len(admitted)} threads instead of [0, 128): "
            f"conds={conds}, extra={sorted(set(admitted) - set(range(128)))[:8]}"
        )


if __name__ == "__main__":
    tilelang.testing.main()
