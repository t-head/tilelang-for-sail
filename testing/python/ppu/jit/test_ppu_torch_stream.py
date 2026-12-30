from contextlib import nullcontext

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ppu.language as T
from tilelang import tvm
from tilelang.backend import create_backend_context
from tilelang.engine.lower import lower_to_host_device_ir
from tilelang.jit.abi import CALLEE_ALLOCATED_OUTPUTS_ATTR, OUT_IDX_ATTR


TARGET = {"kind": "ppu", "arch": "ppu_15"}


def test_non_entry_output_metadata_does_not_select_an_anchor():
    @T.prim_func
    def secondary(a: T.Tensor((128,), "float32"), b: T.Tensor((128,), "float32"), bias: T.int32):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                b[i] = a[i] + bias

    entry = secondary.with_attrs({"global_symbol": "entry", "tirx.is_entry_func": 1})
    context = create_backend_context(TARGET, target_host="c", execution_backend="tvm_ffi")

    def host_body(func):
        host, *_ = lower_to_host_device_ir(tvm.IRModule({"entry": entry, "secondary": func}), context)
        return host["secondary"].body

    with_output_metadata = secondary.with_attrs({CALLEE_ALLOCATED_OUTPUTS_ATTR: 1, OUT_IDX_ATTR: [1]})
    tvm.ir.assert_structural_equal(host_body(secondary), host_body(with_output_metadata), map_free_vars=True)


@tilelang.testing.requires_ppu_compute_version(1, 5)
@pytest.mark.parametrize("call_kind", ["adapter", "adapter_with_ppu_stream", "exported_ffi"])
def test_torch_graph_uses_current_stream_and_restores_ppu_context(call_kind, tmp_path, monkeypatch):
    if call_kind == "exported_ffi":
        monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")

    @T.prim_func
    def add_one(A: T.Tensor((256,), "float32"), B: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                B[i] = A[i] + 1

    kernel = tilelang.compile(add_one, target=TARGET, execution_backend="tvm_ffi")
    launch = kernel
    if call_kind == "exported_ffi":
        path = str(tmp_path / "add_one.so")
        kernel.export_library(path)
        launch = tvm.runtime.load_module(path)["add_one"]

    device_id = torch.cuda.current_device()
    ppu_device = tvm.device(kernel.target.get_target_device_type(), device_id)
    cuda_device = tvm.device("cuda", device_id)
    a = torch.full((256,), 41.0, device="cuda")
    b = torch.empty_like(a)
    capture_stream = torch.cuda.Stream()
    stream_context = nullcontext()
    if call_kind == "adapter_with_ppu_stream":
        other_stream = torch.cuda.Stream()
        stream_context = tvm.ffi.use_raw_stream(ppu_device, other_stream.cuda_stream)

    with stream_context:
        previous_ppu = tvm.ffi.get_raw_stream(ppu_device)
        previous_cuda = tvm.ffi.get_raw_stream(cuda_device)
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            launch(a, b)
        assert tvm.ffi.get_raw_stream(ppu_device) == previous_ppu
        assert tvm.ffi.get_raw_stream(cuda_device) == previous_cuda
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            launch(a, b)
        assert tvm.ffi.get_raw_stream(ppu_device) == previous_ppu
        assert tvm.ffi.get_raw_stream(cuda_device) == previous_cuda
        torch.cuda.synchronize()
        a.fill_(17.0)
        b.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(b, torch.full_like(b, 18.0))


@tilelang.testing.requires_ppu_compute_version(1, 5)
@pytest.mark.parametrize("exported", [False, True], ids=["adapter", "exported_ffi"])
def test_allocator_anchor_captures_when_inputs_are_host_mapped(exported, tmp_path, monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")

    @T.prim_func
    def anchored(a: T.Tensor((256,), "float32"), b: T.Tensor((256,), "float32")):
        T.annotate_host_mapped_buffers(a)
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                b[i] = a[i] + 1

    kernel = tilelang.compile(anchored, out_idx=[-1], target=TARGET, execution_backend="tvm_ffi")
    a = torch.full((256,), 41.0, pin_memory=True)
    launch, args = kernel, (a,)
    if exported:
        path = str(tmp_path / "anchored.so")
        kernel.export_library(path)
        launch = tvm.runtime.load_module(path)["anchored"]
        args = (a, torch.empty(0, device="cuda"))

    ppu_device = tvm.device(kernel.target.get_target_device_type(), torch.cuda.current_device())
    stream = torch.cuda.Stream()
    other_stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with tvm.ffi.use_raw_stream(ppu_device, other_stream.cuda_stream):
        with torch.cuda.stream(stream):
            launch(*args)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            b = launch(*args)
        assert tvm.ffi.get_raw_stream(ppu_device) == other_stream.cuda_stream

    stream.synchronize()
    a.fill_(17.0)
    b.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(b, torch.full_like(b, 18.0))
