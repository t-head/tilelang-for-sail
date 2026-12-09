import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.ppu.transform
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_full_bank_swizzled_layout


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})
NO_IMPLICIT = "no_implicit_async_commit_wait"
REQUIRE_ASYNC = "tl.ppu_ws_require_async"
AIU_FALLBACK_COMMIT = "tl.ppu_ws_aiu_fallback_commit"


def _lower(program, enable_aiu=True):
    mod = tvm.IRModule.from_expr(program)
    with PPU_TARGET, tvm.transform.PassContext(config={"tl.disable_aiu_lower": not enable_aiu}):
        mod = tvm.tirx.transform.BindTarget(PPU_TARGET)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.ppu.transform.LayoutInference()(mod)
        mod = tilelang.ppu.transform.LowerTileOp()(mod)
    return mod["main"]


def _calls(stmt, op_name=None):
    calls = []

    def visit(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and (op_name is None or node.op.name == op_name):
            calls.append(node)

    tvm.tirx.stmt_functor.post_order_visit(stmt, visit)
    return calls


def _shared_stores(stmt):
    stores = []

    def visit(node):
        if isinstance(node, tvm.tirx.BufferStore) and node.buffer.scope().startswith("shared"):
            stores.append(node)

    tvm.tirx.stmt_functor.post_order_visit(stmt, visit)
    return stores


def _aiu_program(annotations, dtype="float16", prefer_instruction=None, swizzled=True, cols=64, threads=128):
    @T.prim_func
    def main(A: T.Tensor((16, cols), dtype), B: T.Tensor((16, cols), dtype)):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((16, cols), dtype)
            if swizzled:
                T.annotate_layout({shared: make_full_bank_swizzled_layout(shared)})
            T.copy(A, shared, prefer_instruction=prefer_instruction, annotations=annotations)
            tx = T.get_thread_binding()
            if tx < 64:
                B[0, tx] = shared[0, tx]

    return main


@pytest.mark.parametrize("threads", [32, 64])
def test_ws_aiu_no_implicit_emits_only_issues_inside_active_guard(threads):
    func = _aiu_program({NO_IMPLICIT: 1}, prefer_instruction="aiu", cols=128, threads=threads)
    lowered = _lower(func)

    loads = _calls(lowered.body, "tl.ppu_aiu_load")
    expected_loads = 2 if threads == 32 else 1
    assert len(loads) == expected_loads
    assert all(int(load.annotations.get(NO_IMPLICIT, 0)) == 1 for load in loads)
    assert not _calls(lowered.body, "tirx.ptx_commit_group")
    assert not _calls(lowered.body, "tirx.ptx_wait_group")
    assert not _calls(lowered.body, "tirx.ptx_arrive_barrier")
    assert not _calls(lowered.body, "tirx.ptx_cp_async_barrier")
    assert not _calls(lowered.body, "tl.ptx_cp_async_barrier_noinc")

    active_guards = []

    def find_active_guard(node):
        if isinstance(node, tvm.tirx.IfThenElse) and _calls(node.then_case, "tl.ppu_aiu_load"):
            active_guards.append(node)

    tvm.tirx.stmt_functor.post_order_visit(lowered.body, find_active_guard)
    assert len(active_guards) == 1
    guarded_loads = _calls(active_guards[0].then_case, "tl.ppu_aiu_load")
    assert len(guarded_loads) == expected_loads


def test_ws_aiu_no_implicit_rejects_deep_aiu_fallback():
    func = _aiu_program({NO_IMPLICIT: 1}, prefer_instruction="aiu", swizzled=False)
    with pytest.raises(tvm.error.InternalError, match='prefer_instruction="aiu" could not be honored'):
        _lower(func)


def test_automatic_aiu_cp_fallback_owns_exactly_one_commit():
    def make_program(with_marker):
        annotations = {NO_IMPLICIT: 1}
        if with_marker:
            annotations[AIU_FALLBACK_COMMIT] = 1

        @T.prim_func
        def main(A: T.Tensor((16, 66), "float16"), B: T.Tensor((16, 64), "float16")):
            with T.Kernel(1, threads=128):
                shared = T.alloc_shared((16, 64), "float16")
                T.annotate_layout({shared: make_full_bank_swizzled_layout(shared)})
                T.copy(A[:, :64], shared, annotations=annotations)
                tx = T.get_thread_binding()
                if tx < 64:
                    B[0, tx] = shared[0, tx]

        return main

    fallback = _lower(make_program(with_marker=True))
    assert _calls(fallback.body, "tl.ptx_cp_async")
    assert not _calls(fallback.body, "tl.ppu_aiu_load")
    assert len(_calls(fallback.body, "tirx.ptx_commit_group")) == 1
    assert not _calls(fallback.body, "tirx.ptx_wait_group")

    ordinary = _lower(make_program(with_marker=False))
    assert _calls(ordinary.body, "tl.ptx_cp_async")
    assert not _calls(ordinary.body, "tirx.ptx_commit_group")


def _subword_program(require_async, aiu_fallback_commit=False):
    annotations = {NO_IMPLICIT: 1}
    if require_async:
        annotations[REQUIRE_ASYNC] = 1
    if aiu_fallback_commit:
        annotations[AIU_FALLBACK_COMMIT] = 1

    @T.prim_func
    def main(A: T.Tensor((65,), "uint16"), B: T.Tensor((65,), "uint16")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((65,), "uint16")
            T.copy(A, shared, annotations=annotations)
            tx = T.get_thread_binding()
            if tx < 65:
                B[tx] = shared[tx]

    return main


def test_ws_require_async_rejects_synchronous_subword_fallback():
    with pytest.raises(tvm.error.InternalError, match="subword alignment"):
        _lower(_subword_program(require_async=True))
    with pytest.raises(tvm.error.InternalError, match="subword alignment"):
        _lower(_subword_program(require_async=False, aiu_fallback_commit=True))

    ordinary = _lower(_subword_program(require_async=False))
    assert not _calls(ordinary.body, "tl.ptx_cp_async")
    assert _shared_stores(ordinary.body)


def test_ws_require_async_rejects_ptx_injector_miss():
    @T.prim_func
    def main(A: T.Tensor((2, 16), "uint8"), B: T.Tensor((2, 16), "uint8")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((2, 16), "uint8")
            T.annotate_layout({shared: T.Layout((2, 16), lambda i, j: i * 16 + (j ^ (i * 4)))})
            T.copy(A, shared, annotations={NO_IMPLICIT: 1, REQUIRE_ASYNC: 1})
            tx = T.get_thread_binding()
            if tx < 32:
                B[tx // 16, tx % 16] = shared[tx // 16, tx % 16]

    with pytest.raises(tvm.error.InternalError, match="InjectPTXAsyncCopy"):
        _lower(main)


if __name__ == "__main__":
    tilelang.testing.main()
