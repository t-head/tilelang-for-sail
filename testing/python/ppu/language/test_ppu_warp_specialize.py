"""Frontend checks for handwritten PPU warp specialization with plain stores."""

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_full_bank_swizzled_layout, make_linear_layout
from tvm import tirx


THREADS = 384
PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def test_ws_dialect_exports():
    from tilelang.cuda import language as cuda_language

    exports = set(T.__all__)
    shared_ws_exports = {"ws", "WarpSpecialize", "WarpSpecializeFrame"}
    shared_barrier_exports = {"barrier_arrive", "barrier_wait", "mbarrier_arrive", "mbarrier_wait_parity"}
    assert shared_ws_exports | shared_barrier_exports <= exports
    assert {"setmaxnreg", "set_max_nreg"}.isdisjoint(exports)
    for name in shared_ws_exports:
        assert getattr(T, name) is getattr(cuda_language, name)


def _store_kernel(*groups):
    @T.prim_func
    def main(out: T.Tensor((THREADS,), "int32")):
        with T.Kernel(1, threads=THREADS):
            tx = T.get_thread_binding()
            out[tx] = 0
            with T.ws(*groups):
                out[tx] = 1

    return main


def _shared_sync_kernel(role, use_ws):
    start = role * 128

    @T.prim_func
    def main(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((128,), T.float32)
            B[tx] = -1.0
            if use_ws:
                with T.ws(role):
                    shared[tx - start] = A[tx]
                    B[tx] = shared[(tx - start + 1) % 128] + 1.0
            elif role == 0:
                if tx < 128:
                    shared[tx] = A[tx]
                    B[tx] = shared[(tx + 1) % 128] + 1.0
            else:
                if tx >= 128:
                    shared[tx - 128] = A[tx]
                    B[tx] = shared[(tx - 127) % 128] + 1.0

    return main


def _get_ws_if(func):
    frames = []

    def visit(node):
        if isinstance(node, tirx.IfThenElse):
            frames.append(node)

    tirx.stmt_functor.post_order_visit(func.body, visit)
    assert len(frames) == 1
    return frames[0]


def _evaluate_guard(expr, lane):
    if isinstance(expr, tirx.Var):
        return lane
    if isinstance(expr, tirx.IntImm):
        return int(expr.value)
    operations = {
        tirx.GE: lambda a, b: a >= b,
        tirx.LT: lambda a, b: a < b,
        tirx.And: lambda a, b: a and b,
        tirx.Or: lambda a, b: a or b,
    }
    return operations[type(expr)](
        _evaluate_guard(expr.a, lane),
        _evaluate_guard(expr.b, lane),
    )


def _assert_plain_store_guard(groups, selected_ranges):
    guard = _get_ws_if(_store_kernel(*groups))
    stores = []
    tirx.stmt_functor.post_order_visit(
        guard.then_case,
        lambda node: stores.append(node) if isinstance(node, tirx.BufferStore) else None,
    )
    assert len(stores) == 1
    assert stores[0].buffer.name == "out"
    assert int(stores[0].value.value) == 1

    for lane in range(THREADS):
        expected = any(start <= lane < stop for start, stop in selected_ranges)
        assert bool(_evaluate_guard(guard.condition, lane)) == expected, f"Wrong guard at thread {lane}"
    return guard


def test_ws_negative_one_plain_store_runs_on_every_thread():
    guard = _assert_plain_store_guard((-1,), ((0, THREADS),))
    assert isinstance(guard.condition, tirx.IntImm)
    assert int(guard.condition.value) == 1


@pytest.mark.parametrize(("group", "start"), [(0, 0), (1, 128)])
def test_ws_single_group_plain_store(group, start):
    guard = _assert_plain_store_guard((group,), ((start, start + 128),))
    assert isinstance(guard.condition, tirx.And)


def test_ws_consecutive_groups_plain_store_uses_merged_range():
    guard = _assert_plain_store_guard((0, 1), ((0, 256),))
    assert isinstance(guard.condition, tirx.And)


def test_ws_nonconsecutive_groups_plain_store_uses_or():
    guard = _assert_plain_store_guard((0, 2), ((0, 128), (256, 384)))
    assert isinstance(guard.condition, tirx.Or)
    assert isinstance(guard.condition.a, tirx.And)
    assert isinstance(guard.condition.b, tirx.And)


@tilelang.testing.requires_ppu
def test_ws_nonconsecutive_groups_reject_tile_ops():
    @T.prim_func
    def main(
        A: T.Tensor((16, 64), T.bfloat16),
        B: T.Tensor((16, 64), T.bfloat16),
    ):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((16, 64), T.bfloat16)
            with T.ws(0, 2):
                T.copy(A, shared, prefer_instruction="aiu")
            T.copy(shared, B)

    with pytest.raises(tvm.error.InternalError, match="Non-consecutive T.ws.*contiguous"):
        tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)


@tilelang.testing.requires_ppu
def test_ws_nonconsecutive_groups_reject_parallel():
    @T.prim_func
    def main(B: T.Tensor((THREADS, 128), T.float32)):
        with T.Kernel(1, threads=THREADS):
            tx = T.get_thread_binding()
            with T.ws(0, 2):
                for i in T.Parallel(128):
                    B[tx, i] = 0.0

    with pytest.raises(tvm.error.InternalError, match="Non-consecutive T.ws.*contiguous"):
        tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)


@tilelang.testing.requires_ppu
def test_ws_nonconsecutive_groups_reject_automatic_shared_sync():
    @T.prim_func
    def main(
        A: T.Tensor((THREADS,), T.float32),
        B: T.Tensor((THREADS,), T.float32),
    ):
        with T.Kernel(1, threads=THREADS):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((128,), T.float32)
            with T.ws(0, 2):
                shared[tx % 128] = A[tx]
                B[tx] = shared[tx % 128] + 1.0

    with pytest.raises(tvm.error.InternalError, match="Non-consecutive T.ws.*shared accesses"):
        tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)

    with tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": True}):
        artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


@tilelang.testing.requires_ppu
def test_ws_consecutive_groups_allow_shared_access():
    @T.prim_func
    def main(
        A: T.Tensor((256,), T.float32),
        B: T.Tensor((256,), T.float32),
    ):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((256,), T.float32)
            with T.ws(0, 1):
                shared[tx] = A[tx]
                B[tx] = shared[tx] + 1.0

    artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("role", [0, 1])
@pytest.mark.parametrize("use_ws", [False, True])
def test_plain_if_and_ws_automatic_shared_sync(role, use_ws):
    kernel = tilelang.compile(
        _shared_sync_kernel(role, use_ws),
        out_idx=[1],
        target=PPU_TARGET,
    )
    source = kernel.get_kernel_source()
    declaration_end = source.index(";", source.index("extern __shared__"))
    write = source.index("shared[", declaration_end)
    if use_ws:
        sync = source.index("tl::__sync_thread_partial(")
        assert "__syncthreads()" not in source
        assert "}" not in source[write:sync]
    else:
        sync = source.index("__syncthreads()")
        assert "tl::__sync_thread_partial(" not in source
        assert "}" in source[write:sync]
    read = source.index("B[", sync)
    assert write < sync < read

    a = torch.arange(256, device="cuda", dtype=torch.int32).to(torch.float32)
    expected = torch.full((256,), -1.0, device="cuda", dtype=torch.float32)
    start = role * 128
    lanes = torch.arange(128, device="cuda")
    expected[start : start + 128] = a[start + (lanes + 1) % 128] + 1.0
    for _ in range(3):
        torch.testing.assert_close(kernel(a), expected, rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize(
    ("groups", "selected_ranges"),
    [
        ((-1,), ((0, THREADS),)),
        ((0,), ((0, 128),)),
        ((1,), ((128, 256),)),
        ((0, 1), ((0, 256),)),
        ((0, 2), ((0, 128), (256, 384))),
    ],
)
def test_ws_plain_store_runtime(groups, selected_ranges):
    kernel = tilelang.compile(_store_kernel(*groups), out_idx=[0], target=PPU_TARGET)
    source = kernel.get_kernel_source()
    if groups != (-1,):
        assert "__builtin_ppu_to_uniform_b32" in source
    expected = torch.zeros(THREADS, dtype=torch.int32)
    for start, stop in selected_ranges:
        expected[start:stop] = 1
    torch.testing.assert_close(kernel().cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_ws_nonzero_group_aiu_same_role_sync():
    @T.prim_func
    def main(
        A: T.Tensor((16, 64), T.bfloat16),
        B: T.Tensor((16, 64), T.bfloat16),
    ):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((16, 64), T.bfloat16)
            T.annotate_layout({shared: make_full_bank_swizzled_layout(shared)})
            with T.ws(1):
                T.copy(A, shared, prefer_instruction="aiu")
                T.sync_threads(7, 128)
                T.copy(shared, B)

    kernel = tilelang.compile(
        main,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs={"tl.disable_aiu_lower": False, "tl.disable_thread_storage_sync": True},
    )
    source = kernel.get_kernel_source()
    assert "tl::aiu_load(" in source
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1
    assert source.index("tl::cp_async_wait<0>()") < source.index("tl::__sync_thread_partial(7, 128);")
    a = torch.arange(1024, device="cuda").reshape(16, 64).bfloat16()
    torch.testing.assert_close(kernel(a), a, rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_ws_cross_role_aiu_full_empty_protocol():
    steps = 4

    @T.prim_func
    def main(
        A: T.Tensor((steps, 128), T.uint8),
        B: T.Tensor((steps, 128), T.uint8),
    ):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((128,), T.uint8)
            full = T.alloc_barrier(128)
            empty = T.alloc_barrier(128)
            with T.ws(0):
                for step in T.serial(steps):
                    if step > 0:
                        T.barrier_wait(empty[0], (step - 1) % 2)
                    if tx < 160:
                        T.ppu_aiu_load(
                            T.access_ptr(shared[0], "w"),
                            T.access_ptr(A[step, 0], "r"),
                            128,
                            1,
                            128,
                            1,
                            128,
                            0,
                            0,
                            0,
                            0,
                        )
                        T.ptx_commit_group()
                        T.ptx_wait_group(0)
                    T.barrier_arrive(full[0])
            with T.ws(1):
                for step in T.serial(steps):
                    T.barrier_wait(full[0], step % 2)
                    T.copy(shared, B[step, :])
                    T.barrier_arrive(empty[0])

    kernel = tilelang.compile(
        main,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs={"tl.disable_thread_storage_sync": True},
    )
    source = kernel.get_kernel_source()
    assert source.count("tl::aiu_load") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1
    assert source.index("tl::cp_async_wait<0>()") < source.index(".arrive();")
    a = torch.arange(steps * 128, device="cuda", dtype=torch.int32).to(torch.uint8).reshape(steps, 128)
    for _ in range(3):
        torch.testing.assert_close(kernel(a), a, rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_ws_cross_role_compiler_aiu_drains_before_release():
    steps = 4

    @T.prim_func
    def main(
        A: T.Tensor((steps, 16, 64), T.bfloat16),
        B: T.Tensor((steps, 16, 64), T.bfloat16),
    ):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((16, 64), T.bfloat16)
            T.annotate_layout({shared: make_full_bank_swizzled_layout(shared)})
            full = T.alloc_barrier(128)
            empty = T.alloc_barrier(128)
            with T.ws(0):
                for step in T.serial(steps):
                    if step > 0:
                        T.barrier_wait(empty[0], (step - 1) % 2)
                    T.copy(A[step, :, :], shared, prefer_instruction="aiu")
                    T.barrier_arrive(full[0])
            with T.ws(1):
                for step in T.serial(steps):
                    T.barrier_wait(full[0], step % 2)
                    T.copy(shared, B[step, :, :])
                    T.barrier_arrive(empty[0])

    kernel = tilelang.compile(
        main,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs={"tl.disable_aiu_lower": False, "tl.disable_thread_storage_sync": True},
    )
    source = kernel.get_kernel_source()
    assert source.count("tl::aiu_load") == 1
    assert source.count("tl::cp_async_commit()") == 1
    aiu_issue = source.index("tl::aiu_load")
    commit = source.index("tl::cp_async_commit()", aiu_issue)
    producer_wait = source.index("tl::cp_async_wait<0>()", commit)
    full_arrive = source.index("full[0].arrive();", producer_wait)
    assert aiu_issue < commit < producer_wait < full_arrive
    a = torch.arange(steps * 1024, device="cuda", dtype=torch.int32).to(torch.bfloat16).reshape(steps, 16, 64)
    for _ in range(3):
        torch.testing.assert_close(kernel(a), a, rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_ws_nonzero_group_copy_gemm_and_partial_sync():
    @T.prim_func
    def main(
        A: T.Tensor((16, 16), T.bfloat16),
        B: T.Tensor((16, 64), T.bfloat16),
        C: T.Tensor((16, 64), T.float32),
    ):
        with T.Kernel(1, threads=256):
            a = T.alloc_fragment((16, 16), T.bfloat16)
            b = T.alloc_shared((16, 64), T.bfloat16)
            c = T.alloc_fragment((16, 64), T.float32)
            T.annotate_layout({b: make_linear_layout(b)})
            with T.ws(1):
                T.copy(A, a)
                T.copy(B, b)
                T.sync_threads(7, 128)
                T.gemm(a, b, c, clear_accum=True)
                T.copy(c, C)

    kernel = tilelang.compile(
        main,
        out_idx=[2],
        target=PPU_TARGET,
        pass_configs={"tl.disable_thread_storage_sync": True},
    )
    source = kernel.get_kernel_source()
    assert "tl::__sync_thread_partial(7, 128);" in source
    a = torch.eye(16, device="cuda", dtype=torch.bfloat16)
    b = torch.arange(1024, device="cuda").reshape(16, 64).bfloat16()
    torch.testing.assert_close(kernel(a, b), b.float(), rtol=0, atol=0)


def _conditional_gemm_kernel(role, use_ws):
    @T.prim_func
    def main(
        A: T.Tensor((16, 16), T.bfloat16),
        B: T.Tensor((16, 64), T.bfloat16),
        C: T.Tensor((16, 64), T.float32),
    ):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            a = T.alloc_fragment((16, 16), T.bfloat16)
            b = T.alloc_shared((16, 64), T.bfloat16)
            c = T.alloc_fragment((16, 64), T.float32)
            T.annotate_layout({b: make_linear_layout(b)})
            if use_ws:
                with T.ws(role):
                    T.copy(A, a)
                    T.copy(B, b)
                    T.gemm(a, b, c, clear_accum=True)
                    T.copy(c, C)
            elif role == 0:
                if tx < 128:
                    T.copy(A, a)
                    T.copy(B, b)
                    T.gemm(a, b, c, clear_accum=True)
                    T.copy(c, C)
            else:
                if tx >= 128:
                    T.copy(A, a)
                    T.copy(B, b)
                    T.gemm(a, b, c, clear_accum=True)
                    T.copy(c, C)

    return main


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("role", [0, 1])
@pytest.mark.parametrize("use_ws", [False, True])
def test_plain_if_and_ws_copy_gemm_automatic_shared_sync(role, use_ws):
    kernel = tilelang.compile(_conditional_gemm_kernel(role, use_ws), out_idx=[2], target=PPU_TARGET)
    source = kernel.get_kernel_source()
    if use_ws:
        sync = source.index("tl::__sync_thread_partial(")
        assert "__syncthreads()" not in source
    else:
        sync = source.index("__syncthreads()")
        assert "tl::__sync_thread_partial(" not in source
    assert source.index("tl::mma_sync", sync) > sync
    a = torch.eye(16, device="cuda", dtype=torch.bfloat16)
    b = torch.arange(1024, device="cuda").reshape(16, 64).bfloat16()
    for _ in range(3):
        torch.testing.assert_close(kernel(a, b), b.float(), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
