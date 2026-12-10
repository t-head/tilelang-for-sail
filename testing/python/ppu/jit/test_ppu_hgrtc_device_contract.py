from types import SimpleNamespace
import threading
from unittest.mock import Mock

import torch

from tilelang.jit.adapter.hgrtc import is_hgrtc_available
from tilelang.jit.adapter.hgrtc.adapter import HGRTCKernelAdapter
from tilelang.jit.adapter.hgrtc.wrapper import PREDEF_HOST_FUNC_PY


def test_hgrtc_availability_requires_compiler_and_loader(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    monkeypatch.setenv("PPU_SDK", str(sdk))
    assert not is_hgrtc_available()

    (sdk / "bin").mkdir(parents=True)
    (sdk / "bin" / "hgcc").write_bytes(b"compiler")
    assert not is_hgrtc_available()

    (sdk / "lib").mkdir()
    (sdk / "lib" / "libhggc.so").write_bytes(b"loader")
    assert is_hgrtc_available()


def test_hgrtc_adapter_uses_current_device_and_stream(monkeypatch):
    adapter = HGRTCKernelAdapter.__new__(HGRTCKernelAdapter)
    adapter.params = []
    adapter.result_idx = []
    adapter.dynamic_symbolic_map = {}
    adapter.kernels = {}
    adapter._device_lock = threading.Lock()
    adapter._execution_device = 1
    observed = {}

    class FakePyModule:
        def call(self, kernels, *args, ppu_device, stream):
            observed["ppu_device"] = ppu_device
            observed["stream"] = stream

    adapter.pymodule = FakePyModule()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def current_stream(device):
        observed["stream_device"] = device
        return SimpleNamespace(cuda_stream=123)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    adapter._wrap_forward_from_prebuild_lib()

    assert observed == {"ppu_device": 1, "stream": 123, "stream_device": 1}


def test_hgrtc_device_change_reloads_module():
    adapter = HGRTCKernelAdapter.__new__(HGRTCKernelAdapter)
    adapter._execution_device = 0
    adapter.function_names = ["kernel"]
    adapter.lib_generator = SimpleNamespace(
        _device_id=0,
        libpath="cached.hgbin",
        unload=Mock(),
        _load_module=Mock(),
        get_kernel=Mock(return_value="new_handle"),
    )
    adapter.pymodule = SimpleNamespace(_ensure_hg_device=Mock())
    adapter.kernels = {"kernel": "old_handle"}
    adapter._device_lock = threading.Lock()

    adapter._ensure_execution_device(1)
    adapter._ensure_execution_device(1)

    adapter.lib_generator.unload.assert_called_once_with(strict=True)
    adapter.lib_generator._load_module.assert_called_once_with("cached.hgbin")
    adapter.lib_generator.get_kernel.assert_called_once_with("kernel")
    adapter.pymodule._ensure_hg_device.assert_called_once_with(1)
    assert adapter.kernels == {"kernel": "new_handle"}
    assert adapter._execution_device == 1


def test_generated_launcher_is_valid_python():
    source = PREDEF_HOST_FUNC_PY.format("[]", "kernels, ppu_device=0, stream=0", "    _ensure_hg_device(ppu_device)\n")
    compile(source, "<hgrtc-launcher>", "exec")
