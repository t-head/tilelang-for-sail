"""PPU loop-local thread indices for shared and global memory."""

import pytest

import tilelang
import tilelang.testing
from tilelang import tvm
from tilelang.ppu import PassConfigKey, language as T
from tilelang.ppu.transform import LocalizeLaneIndices
from tvm import tirx

pytestmark = tilelang.testing.requires_ppu.marks(support_required="compile-only")


def _loop(body, kind=tirx.ForKind.SERIAL):
    return tirx.For(tirx.Var("i", "int32"), 0, 4, kind, body)


def _rewrite(tx, body, threads=128, warp_size=32):
    iv = tirx.IterVar((0, threads), tx, 1, "threadIdx.x")
    stmt = tirx.AttrStmt(iv, "thread_extent", threads, body)
    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_15", "thread_warp_size": warp_size})
    func = tirx.PrimFunc([], stmt).with_attr("target", target)
    return LocalizeLaneIndices()(tvm.IRModule({"main": func}))["main"].body.body


@pytest.mark.parametrize("scope", ["global", "shared", "shared.dyn"])
def test_localize_addresses_only(scope):
    tx = tirx.Var("tx", "int32")
    buf = tirx.decl_buffer((128,), "int32", scope=scope)
    store = tirx.BufferStore(buf, buf[tx] + tx, [tx])
    loop, after = _rewrite(tx, tirx.SeqStmt([_loop(store), store])).seq
    binding, rewritten = loop.body.seq
    lane = tirx.call_intrin("uint32", tvm.ir.Op.get("tl.ppu_read_laneid"))
    tvm.ir.assert_structural_equal(binding.value, (tx & -32) | tirx.Cast("int32", lane))
    assert rewritten.indices[0].same_as(binding.var)
    assert rewritten.value.a.indices[0].same_as(binding.var)
    assert rewritten.value.b.same_as(tx)
    assert after.indices[0].same_as(tx)


def test_indirect_access_keeps_local_index_and_predicate():
    tx = tirx.Var("tx", "int32")
    local = tirx.decl_buffer((128,), "int32", scope="local")
    buf = tirx.decl_buffer((256,), "int32")
    store = tirx.BufferStore(buf, tx, [local[tx] + tx], tx < 64)
    binding, rewritten = _rewrite(tx, _loop(store)).body.seq
    assert rewritten.indices[0].a.indices[0].same_as(tx)
    assert rewritten.indices[0].b.same_as(binding.var)
    assert rewritten.predicate.a.same_as(tx)


def test_nested_loops_have_independent_bindings():
    tx = tirx.Var("tx", "int32")
    buf = tirx.decl_buffer((128,), "int32")
    store = tirx.BufferStore(buf, tx, [tx])
    loop = _rewrite(tx, _loop(tirx.SeqStmt([_loop(store), store])))
    outer, nested, after = loop.body.seq
    inner, rewritten = nested.body.seq
    assert rewritten.indices[0].same_as(inner.var)
    assert after.indices[0].same_as(outer.var)
    assert not inner.var.same_as(outer.var)


@pytest.mark.parametrize("threads, warp_size", [(16, 32), (48, 32), (128, 64)])
def test_skip_unsupported_thread_layout(threads, warp_size):
    tx = tirx.Var("tx", "int32")
    buf = tirx.decl_buffer((threads,), "int32")
    loop = _loop(tirx.BufferStore(buf, tx, [tx]))
    assert _rewrite(tx, loop, threads, warp_size).same_as(loop)


def test_no_binding_without_eligible_access():
    tx = tirx.Var("tx", "int32")
    local = tirx.decl_buffer((128,), "int32", scope="local")
    buf = tirx.decl_buffer((128,), "int32")
    local_store = tirx.BufferStore(local, tx, [tx])
    invariant = tirx.BufferStore(buf, tx, [0])
    unrolled = _loop(tirx.BufferStore(buf, tx, [tx]), tirx.ForKind.UNROLLED)
    body = tirx.SeqStmt([_loop(local_store), _loop(invariant), unrolled])
    assert _rewrite(tx, body).same_as(body)


def _kernel():
    n = T.dynamic("n")

    @T.prim_func
    def kernel(A: T.Tensor((n, 128), "int32"), B: T.Tensor((n, 128), "int32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            for i in T.serial(n):
                B[i, tx] = A[i, tx] + tx

    return kernel


@pytest.mark.parametrize("arch", ["ppu_10", "ppu_15"])
def test_pipeline_opt_in(arch):
    def source(config):
        with tvm.transform.PassContext(opt_level=3, config=config):
            return tilelang.lower(_kernel(), target={"kind": "ppu", "arch": arch}).kernel_source

    key = PassConfigKey.TL_PPU_LOCALIZE_LANE_INDICES
    default = source({})
    assert "__ppu_read_laneid" not in default
    assert default == source({key: False})
    assert source({key: True}).count("__ppu_read_laneid()") == 1


@tilelang.testing.requires_ppu
def test_lane_index_execution():
    import torch

    kernel = tilelang.compile(_kernel(), target="ppu", out_idx=[1], pass_configs={PassConfigKey.TL_PPU_LOCALIZE_LANE_INDICES: True})
    device = torch.accelerator.current_accelerator()
    a = torch.arange(7 * 128, device=device, dtype=torch.int32).reshape(7, 128)
    torch.testing.assert_close(kernel(a), a + torch.arange(128, device=device, dtype=torch.int32))
