import queue
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import CompileArgs
from tilelang.autotuner.tuner import _BenchmarkWorkerState
from tvm.target import Target


def test_benchmark_worker_reports_timeout_without_signals():
    tuner = AutoTuner(lambda: None, configs=[{}])
    worker_queue = queue.Queue()
    result_queue = queue.Queue()
    start_event = threading.Event()
    release_benchmark = threading.Event()

    def benchmark_target(**_kwargs):
        release_benchmark.wait(timeout=1)
        return 1.0, None

    kernel = object()
    worker_queue.put((kernel, {}, 0))
    worker_queue.put(None)
    start_event.set()

    try:
        tuner._benchmark_worker_loop(
            worker_device=0,
            worker_queue=worker_queue,
            result_queue=result_queue,
            start_event=start_event,
            target_kind="c",
            benchmark_target=benchmark_target,
            timeout=0.01,
            worker_state=_BenchmarkWorkerState(),
        )
    finally:
        release_benchmark.set()

    idx, config, result_kernel, latency, ref_latency, status, error_text = result_queue.get_nowait()
    assert (idx, config) == (0, {})
    assert result_kernel is kernel
    assert latency is None
    assert ref_latency is None
    assert status == "timeout"
    assert error_text == ""


def test_benchmark_worker_discards_inputs_after_timeout():
    tuner = AutoTuner(lambda: None, configs=[{}])
    worker_queue = queue.Queue()
    result_queue = queue.Queue()
    start_event = threading.Event()
    release_benchmark = threading.Event()
    slow_finished = threading.Event()
    cached_inputs = [object()]
    worker_state = _BenchmarkWorkerState(jit_input_tensors=cached_inputs)
    next_inputs = []

    def benchmark_target(*, jit_kernel, benchmark_state, benchmark_device):
        if jit_kernel == "slow":
            try:
                assert benchmark_state.jit_input_tensors is cached_inputs
                assert release_benchmark.wait(timeout=3)
                benchmark_state.jit_input_tensors = cached_inputs
            finally:
                slow_finished.set()
        else:
            next_inputs.append(benchmark_state.jit_input_tensors)
        return 1.0, None

    worker_queue.put(("slow", {}, 0))
    worker_queue.put(("next", {}, 1))
    worker_queue.put(None)
    start_event.set()
    worker = threading.Thread(
        target=tuner._benchmark_worker_loop,
        kwargs=dict(
            worker_device=0,
            worker_queue=worker_queue,
            result_queue=result_queue,
            start_event=start_event,
            target_kind="c",
            benchmark_target=benchmark_target,
            timeout=0.01,
            worker_state=worker_state,
        ),
    )
    worker.start()
    try:
        assert result_queue.get(timeout=3)[5] == "timeout"
        assert result_queue.get(timeout=3)[5] is None
        assert next_inputs == [None]
    finally:
        release_benchmark.set()
        worker.join(timeout=3)
        assert slow_finished.wait(timeout=3)

    assert not worker.is_alive()
    assert worker_state.jit_input_tensors is None


def test_ppu_grouped_compile_mode_and_fallback():
    tuner = AutoTuner(lambda: None, configs=[{}])
    target = Target({"kind": "ppu", "arch": "ppu_15"})
    tuner.compile_args = CompileArgs(target=target, execution_backend="tvm_ffi")
    assert tuner._resolve_grouped_compile_mode(True, 2) == ("ppu", "tvm_ffi", True, "")

    tuner.compile_args = CompileArgs(target=target, execution_backend="cython")
    kind, backend, active, reason = tuner._resolve_grouped_compile_mode(True, 2)
    assert (kind, backend, active) == ("ppu", "cython", False)
    assert "fallback to per-config mode" in reason


def test_ppu_benchmark_devices_are_deduplicated(monkeypatch):
    tuner = AutoTuner(lambda: None, configs=[{}])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    assert tuner._resolve_benchmark_devices(True, [1, 0, 1], "ppu") == (True, [1, 0])


@pytest.mark.parametrize("timeout", [0, 0.1])
def test_ppu_benchmark_worker_scopes_device_at_call_site(monkeypatch, timeout):
    state = {"current": 0}
    set_device_calls = []
    observed = []

    def set_device(device):
        set_device_calls.append(device)
        state["current"] = device

    @contextmanager
    def device_scope(device):
        previous = state["current"]
        state["current"] = device
        try:
            yield
        finally:
            state["current"] = previous

    def current_stream(device=None):
        index = state["current"] if device is None else torch.device(device).index
        return SimpleNamespace(cuda_stream=1000 + index)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)

    def benchmark_target(jit_kernel, benchmark_state, benchmark_device):
        observed.append((benchmark_device, state["current"], torch.cuda.current_stream().cuda_stream))
        return 1.0, None

    tuner = AutoTuner(lambda: None, configs=[{}])
    worker_queue = queue.Queue()
    result_queue = queue.Queue()
    start_event = threading.Event()
    worker_queue.put((object(), {}, 0))
    worker_queue.put(None)
    start_event.set()

    tuner._benchmark_worker_loop(
        worker_device=1,
        worker_queue=worker_queue,
        result_queue=result_queue,
        start_event=start_event,
        target_kind="ppu",
        benchmark_target=benchmark_target,
        timeout=timeout,
        worker_state=_BenchmarkWorkerState(),
    )

    result = result_queue.get_nowait()
    assert result[0] == 0
    assert result[3] == 1.0
    assert result[5] is None
    assert set_device_calls == [1]
    assert observed == [(1, 1, 1001)]
