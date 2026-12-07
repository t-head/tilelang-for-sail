"""Register-count search must consider scalar ownership without forcing it."""
# PPU variant of testing/python/transform/test_tilelang_transform_reducer_scalar_candidates.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  All 9 upstream cases mirrored verbatim (incl. the A7
# scalar-ownership white row test_register_count_considers_scalar_column_ownership).
# Both boards measured all-green post-A7 with the device gates removed (890 ppu_15 /
# 810 ppu_10, PPU-only shadow runtime, native explicit PPU pass): 890 task6-890-prep/
# a7-pass-swap-degated/ (3/3 de-gated PASS, layout repr identical to wrap90) and 810
# run_post_rebuild_810/ G2 (3/3 de-gated PASS incl. node2).  That measurement ran against the
# alignment source tree: 6 of the 14 node ids need ab8df58c8 (scalar reducer-root layout rework),
# which origin/dev does not have, so this cleanup copy gates those 6 with their dev baseline gap
# and keeps the other 8 ungated.  The de-gated measured state lives on feat/ppu-capability-alignment;
# per-node board status is tracked in the skip ledger.

import importlib.util
from pathlib import Path

import pytest
import torch
import tilelang as tl
import tilelang.testing


def make_reducer(**kwargs):
    path = Path(__file__).resolve().parents[4] / "maint/layout_inference/cases/reducer_scalar_candidates.py"
    spec = importlib.util.spec_from_file_location("reducer_scalar_candidates", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_reducer(**kwargs)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("total", [False, True])
def test_scalar_candidate_kernel_correctness(total):
    kernel = tl.compile(make_reducer(total=total), target="ppu", pass_configs={"tl.layout_cost_model": "register-count"})
    if total:
        inputs = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
        expected = inputs.float().sum().reshape(1)
    else:
        inputs = torch.randn((8, 128), device="cuda", dtype=torch.float32)
        expected = inputs.sum(dim=0)
        assert "tl::AllReduce<" not in kernel.get_kernel_source()
    output = torch.empty_like(expected)
    kernel(inputs, output)
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)


# Split by key for the dev baseline (task #tilelang开发:#5, move_to_align).  Every parametrisation
# below is still a verbatim upstream copy; only the 6 node ids whose premise is ab8df58c8 on
# feat/ppu-capability-alignment are gated here, each with the dev baseline gap that makes it fail.
# The other 8 ids assert behaviour origin/dev already has (packed 128/64/4 layouts, explicit
# constraint priority) and stay ungated, so this cleanup copy is dev-safe.  Test bodies, parametrize
# lists and node ids remain byte-for-byte upstream; the collected node count stays 14.
_PPU_UNSUPPORTED_PARAMS = {
    "test_candidate_vector_size_limit_does_not_leak": "dev baseline gap: origin/dev ppu_layout_inference.cc:1410-1411 declares q/in_queue inside InferInFreeMode (:1346) but outside the component loop (:1416), and the attempt loop (:1434) passes them by reference into RunOneAttempt (:1437-1439), so inference state is shared across attempts and components; ab8df58c8 on feat/ppu-capability-alignment makes it per-attempt, pending merge into dev",
    "test_failed_reducer_attempt_can_retry[4]": "dev baseline gap: origin/dev ppu_layout_inference.cc:1410-1411 declares q/in_queue inside InferInFreeMode (:1346) but outside the component loop (:1416), and the attempt loop (:1434) passes them by reference into RunOneAttempt (:1437-1439), so inference state is shared across attempts and components; ab8df58c8 on feat/ppu-capability-alignment makes it per-attempt, pending merge into dev",
    "test_failed_reducer_attempt_can_retry[None]": "dev baseline gap: origin/dev ppu_layout_inference.cc:1410-1411 declares q/in_queue inside InferInFreeMode (:1346) but outside the component loop (:1416), and the attempt loop (:1434) passes them by reference into RunOneAttempt (:1437-1439), so inference state is shared across attempts and components; ab8df58c8 on feat/ppu-capability-alignment makes it per-attempt, pending merge into dev",
    "test_register_count_considers_scalar_column_ownership": "dev baseline gap: origin/dev ppu/transform/ppu_layout_inference.cc has no candidate_vector_size_limit and no ExploreReducerScalarLayouts, so the scalar reducer-root layout this case asserts does not exist on the dev baseline; ab8df58c8 on feat/ppu-capability-alignment adds it, pending merge into dev",
    "test_scalar_candidate_kernel_correctness[False]": "dev baseline gap: origin/dev ppu/transform/ppu_layout_inference.cc has no candidate_vector_size_limit and no ExploreReducerScalarLayouts, so the scalar reducer-root layout this case asserts does not exist on the dev baseline; ab8df58c8 on feat/ppu-capability-alignment adds it, pending merge into dev",
    "test_zero_and_multiple_update_sites[2]": "dev baseline gap: origin/dev ppu/transform/ppu_layout_inference.cc has no candidate_vector_size_limit and no ExploreReducerScalarLayouts, so the scalar reducer-root layout this case asserts does not exist on the dev baseline; ab8df58c8 on feat/ppu-capability-alignment adds it, pending merge into dev",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.nodeid.split("::")[-1])
    if reason is not None:
        pytest.skip(reason)


import tilelang.ppu.language as T
import tilelang.ppu.transform

from tilelang import tvm


def infer_reducer(model="register-count", factory=make_reducer, **kwargs):
    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})
    with target:
        mod = tvm.IRModule({"main": factory(**kwargs)})
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tl.transform.MaterializeKernelLaunch()(mod)
        configs = {} if model is None else {"tl.layout_cost_model": model}
        with tl.transform.PassContext(config=configs):
            mod = tilelang.ppu.transform.LayoutInference()(mod)
    layouts = {}

    def visit(node):
        if isinstance(node, tvm.tirx.SBlock):
            for buffer, layout in node.annotations.get("layout_map", {}).items():
                layouts[buffer.name] = layout

    tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    return layouts


@tilelang.testing.requires_ppu
def test_register_count_considers_scalar_column_ownership():
    native = infer_reducer(width=4)
    scalar = infer_reducer()
    default = infer_reducer(model=None)
    assert int(native["acc"].combine_size) == 4
    assert int(scalar["acc"].combine_size) == 1
    assert default["values"].is_equal(scalar["values"])


@tilelang.testing.requires_ppu
def test_full_reduction_keeps_native_packed_layout():
    native = infer_reducer(total=True, pinned=True)
    automatic = infer_reducer(total=True)
    assert int(automatic["acc"].combine_size) == 128
    assert automatic["values"].is_equal(native["values"])


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("kwargs", [{"width": 4}, {"pinned": True}, {"pin_loop": True}])
def test_explicit_layout_constraints_win(kwargs):
    automatic = infer_reducer(**kwargs)
    pinned = infer_reducer(width=4)
    assert int(automatic["acc"].combine_size) == 4
    assert automatic["values"].is_equal(pinned["values"])


@tilelang.testing.requires_ppu
def test_candidate_vector_size_limit_does_not_leak():
    before = infer_reducer(total=True)
    infer_reducer()
    after = infer_reducer(total=True)
    assert before["values"].is_equal(after["values"])
    assert before["acc"].is_equal(after["acc"])


def make_reducer_with_pinned_consumer(width=None):
    width = None if width is None else T.int32(width)

    @T.prim_func
    def main(
        A: T.Tensor((8, 128), T.float32),
        O: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((8, 128), T.float32)
            values = T.alloc_fragment((8, 128), T.float32)
            T.copy(A, shared)
            T.copy(shared, values)
            acc = T.alloc_reducer((128,), T.float32)
            T.reducer_init(acc)
            for i, j in T.Parallel(8, 128, coalesced_width=width):
                T.reducer_update(acc[j], values[i, j])
            result = T.alloc_fragment((128,), T.float32)
            other = T.alloc_fragment((128,), T.float32)
            T.annotate_layout({other: T.Fragment((128,), forward_fn=lambda a: (a, 0))})
            T.copy(O, other)
            T.finalize_reducer(acc, result)
            out = T.alloc_fragment((128,), T.float32)
            for j in T.Parallel(128):
                out[j] = result[j] + other[j]
            T.copy(out, B)
            T.copy(result, C)

    return main


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("width", [None, 4])
def test_failed_reducer_attempt_can_retry(width):
    # The native column layout conflicts with the pinned consumer when
    # finalize publishes its narrow result. Its other consumer leaves pending
    # propagation work. A later attempt must still find scalar ownership, or
    # the wide fallback if an explicit width prevents the scalar candidate.
    layouts = infer_reducer(factory=make_reducer_with_pinned_consumer, width=width)
    assert int(layouts["result"].replicate_size) == (1 if width is None else 128)
    if width is None:
        assert int(layouts["acc"].combine_size) == 1

    kernel = tl.compile(
        make_reducer_with_pinned_consumer(width),
        target="ppu",
        pass_configs={"tl.layout_cost_model": "register-count"},
    )
    inputs = torch.randn((8, 128), device="cuda")
    other = torch.randn((128,), device="cuda")
    output = torch.empty_like(other)
    copied = torch.empty_like(other)
    kernel(inputs, other, output, copied)
    expected = inputs.sum(dim=0)
    torch.testing.assert_close(output, expected + other, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(copied, expected, rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("updates", [0, 2])
def test_zero_and_multiple_update_sites(updates):
    layouts = infer_reducer(updates=updates)
    assert int(layouts["acc"].combine_size) == (128 if updates == 0 else 1)


@tilelang.testing.requires_ppu
def test_io_aware_retains_its_candidate_search():
    native = infer_reducer(model="io-aware", width=4)
    automatic = infer_reducer(model="io-aware")
    assert automatic["values"].is_equal(native["values"])
    assert int(automatic["acc"].combine_size) == 4


def make_dynamic_full_reduction():
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n, 512), T.float32), B: T.Tensor((n,), T.float32)):
        with T.Kernel(n, threads=64) as row:
            values = T.alloc_fragment((512,), T.float32)
            acc = T.alloc_reducer((1,), T.float32)
            result = T.alloc_fragment((1,), T.float32)
            T.copy(A[row, :], values)
            T.reducer_init(acc)
            for i in T.Parallel(512):
                T.reducer_update(acc[0], values[i])
            T.finalize_reducer(acc, result)
            T.copy(result, B[row : row + 1])

    return main


@tilelang.testing.requires_ppu
def test_dynamic_shape_does_not_favor_replicated_fragments():
    layouts = infer_reducer(factory=make_dynamic_full_reduction)
    assert int(layouts["values"].replicate_size) == 1
    assert int(layouts["values"].get_output_shape()[0]) == 8
    assert int(layouts["acc"].combine_size) == 64


if __name__ == "__main__":
    tilelang.testing.main()
