import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.ppu.transform
import tilelang.testing
from tilelang import tvm
from tilelang.testing.ir import collect_calls, collect_nodes


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def _apply_barrier_pass(func):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with PPU_TARGET:
        mod = tvm.tirx.transform.BindTarget(PPU_TARGET)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.ppu.transform.LowerSharedBarrier()(mod)
    return mod


def _calls(stmt, op_name):
    return collect_calls(stmt, op=op_name)


def _barrier_blocks(mod):
    return [
        block for block in collect_nodes(mod, tvm.tirx.SBlock) if any(buffer.scope() == "shared.barrier" for buffer in block.alloc_buffers)
    ]


def test_lower_shared_barrier_ppu_initializes_once_before_role_branches():
    @T.prim_func
    def func():
        with T.Kernel(1, threads=256):
            barriers = T.alloc_barrier([128, 128])
            tx = T.get_thread_binding()
            if tx < 128:
                T.mbarrier_arrive(barriers[0])
            else:
                T.mbarrier_arrive(barriers[1])

    mod = _apply_barrier_pass(func)
    blocks = _barrier_blocks(mod)
    assert len(blocks) == 1

    prelude = blocks[0].body
    assert isinstance(prelude, tvm.tirx.SeqStmt)
    assert len(prelude.seq) == 3
    init_guard, sync, roles = prelude.seq

    assert isinstance(init_guard, tvm.tirx.IfThenElse)
    assert isinstance(init_guard.condition, tvm.tirx.EQ)
    assert init_guard.condition.a.name == "tx"
    assert init_guard.condition.b.value == 0
    init_calls = _calls(init_guard.then_case, "tirx.ptx_init_barrier_thread_count")
    assert len(init_calls) == 2
    assert [call.args[1].value for call in init_calls] == [128, 128]

    syncs = _calls(sync, "tirx.tvm_storage_sync")
    assert len(syncs) == 1
    assert syncs[0].args[0].value == "shared"

    assert isinstance(roles, tvm.tirx.IfThenElse)
    assert not _calls(roles, "tirx.ptx_init_barrier_thread_count")
    assert len(_calls(roles, "tirx.ptx_arrive_barrier")) == 2
    assert not _calls(prelude, "tl.ptx_fence_barrier_init")
    assert not _calls(prelude, "tl.tl_shuffle_elect")


@pytest.mark.parametrize(
    ("threads", "expected_dimensions"),
    [((32, 2), {"tx", "ty"}), ((32, 1, 2), {"tx", "tz"})],
)
def test_lower_shared_barrier_ppu_multidimensional_initializes_on_logical_zero(threads, expected_dimensions):
    @T.prim_func
    def func():
        with T.Kernel(1, threads=threads):
            barriers = T.alloc_barrier([32, 32])
            T.mbarrier_arrive(barriers[0])

    mod = _apply_barrier_pass(func)
    blocks = _barrier_blocks(mod)
    assert len(blocks) == 1
    assert isinstance(blocks[0].body, tvm.tirx.SeqStmt)
    init_guard, sync, original_body = blocks[0].body.seq
    assert isinstance(init_guard, tvm.tirx.IfThenElse)

    zero_comparisons = []

    def collect_zero_comparison(node):
        if isinstance(node, tvm.tirx.EQ) and int(node.b.value) == 0:
            zero_comparisons.append(node.a.name)

    tvm.tirx.stmt_functor.post_order_visit(init_guard.condition, collect_zero_comparison)
    assert set(zero_comparisons) == expected_dimensions
    assert len(_calls(init_guard.then_case, "tirx.ptx_init_barrier_thread_count")) == 2
    if init_guard.else_case is not None:
        assert not _calls(init_guard.else_case, "tirx.ptx_init_barrier_thread_count")
    assert len(_calls(sync, "tirx.tvm_storage_sync")) == 1
    assert not _calls(original_body, "tirx.ptx_init_barrier_thread_count")
    assert len(_calls(blocks[0].body, "tirx.tvm_storage_sync")) == 1


def test_lower_shared_barrier_hoists_nested_role_allocation():
    @T.prim_func
    def func():
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            if tx >= 128:
                with T.sblock("role"):
                    barriers = T.alloc_barrier([128, 128])
                    T.mbarrier_arrive(barriers[0])
                    T.mbarrier_wait_parity(barriers[0], 0)

    mod = _apply_barrier_pass(func)
    blocks = _barrier_blocks(mod)
    assert len(blocks) == 1
    prelude = blocks[0].body
    assert isinstance(prelude, tvm.tirx.SeqStmt)
    init_guard, sync, roles = prelude.seq
    assert isinstance(init_guard.condition, tvm.tirx.EQ)
    assert init_guard.condition.a.name == "tx"
    assert init_guard.condition.b.value == 0
    assert len(_calls(init_guard.then_case, "tirx.ptx_init_barrier_thread_count")) == 2
    assert len(_calls(sync, "tirx.tvm_storage_sync")) == 1
    assert not _calls(roles, "tirx.ptx_init_barrier_thread_count")
    assert not _calls(roles, "tirx.tvm_storage_sync")

    source = tilelang.lower(func, target=PPU_TARGET, enable_device_compile=False).kernel_source
    body = source[source.rindex("__global__") :]
    assert body.count(".init(128);") == 2
    role_start = body.index("if (128 <=")
    assert body.rindex(".init(128);") < role_start
    assert "__syncthreads();" in body[:role_start]
    assert ".init(" not in body[role_start:]


@pytest.mark.parametrize("loop_kind", ["for", "while", "for_if"])
def test_lower_shared_barrier_rejects_loop_nested_allocation(loop_kind):
    @T.prim_func
    def func():
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if loop_kind == "while":
                with T.While(tx < 0), T.sblock("loop_barrier"):
                    barriers = T.alloc_barrier([128])
                    T.mbarrier_arrive(barriers[0])
            else:
                for _ in T.serial(2):
                    if loop_kind == "for_if":
                        if tx >= 128:
                            with T.sblock("loop_barrier"):
                                barriers = T.alloc_barrier([128])
                                T.mbarrier_arrive(barriers[0])
                    else:
                        with T.sblock("loop_barrier"):
                            barriers = T.alloc_barrier([128])
                            T.mbarrier_arrive(barriers[0])

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with PPU_TARGET:
        mod = tvm.tirx.transform.BindTarget(PPU_TARGET)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        before = mod.script()
        with pytest.raises(tvm.error.InternalError, match="For/While"):
            tilelang.ppu.transform.LowerSharedBarrier()(mod)
        assert mod.script() == before


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_nested_role_barrier_runtime():
    @T.prim_func
    def func(out: T.Tensor((256,), "int32")):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            out[tx] = 0
            if tx >= 128:
                with T.sblock("role"):
                    barrier = T.alloc_barrier(128)
                    T.mbarrier_arrive(barrier)
                    T.mbarrier_wait_parity(barrier, 0)
                    out[tx] = 1

    kernel = tilelang.compile(func, out_idx=[0], target=PPU_TARGET)
    expected = (torch.arange(256, dtype=torch.int32) >= 128).to(torch.int32)
    for _ in range(3):
        torch.testing.assert_close(kernel().cpu(), expected, rtol=0, atol=0)


def test_lower_shared_barrier_ppu_rejects_cluster_barriers():
    @T.prim_func
    def func():
        with T.Kernel(1, threads=128):
            barrier = T.alloc_buffer([1], "uint64", scope="shared.cluster_barrier")
            T.mbarrier_arrive(barrier)

    with pytest.raises(tvm.error.InternalError, match="shared.cluster_barrier"):
        _apply_barrier_pass(func)


def test_ppu_barrier_codegen_uses_dynamic_phase_and_header():
    @T.prim_func
    def func():
        with T.Kernel(1, threads=128):
            barrier = T.alloc_barrier(128)
            tx = T.get_thread_binding()
            T.mbarrier_arrive(barrier)
            T.mbarrier_wait_parity(barrier, tx & 1)

    source = tilelang.lower(func, target=PPU_TARGET, enable_device_compile=False).kernel_source
    body = source[source.rindex("__global__") :]
    assert "#include <tl_templates/ppu/barrier.h>" in source
    assert ".init(128);" in body
    assert ".arrive();" in body
    wait_lines = [line for line in body.splitlines() if ".wait(" in line]
    assert any("threadIdx.x" in line and "& 1" in line for line in wait_lines)
    assert "ptx_fence_barrier_init" not in body
    assert "setmaxnreg" not in body


if __name__ == "__main__":
    tilelang.testing.main()
