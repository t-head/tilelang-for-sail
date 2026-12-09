"""PPU mirror of the hanging-compiler timeout case of testing/python/jit/test_tilelang_jit_diagnostics.py.

The upstream case mocks nvcc.subprocess.Popen and expects the NVCC timeout RuntimeError; on PPU the
compile goes through hgcc.compile_ppu, which uses subprocess.run, so the stub hangs that call instead
and expects the matching HGCC timeout report.
"""

import logging
import subprocess

import pytest

import tilelang.ppu.language as T
import tilelang.testing
from tilelang.ppu.target import _detect_ppu_target

_REAL_SUBPROCESS_RUN = subprocess.run


@pytest.fixture
def capture_tilelang_logs():
    import tilelang  # noqa: F401

    tilelang_logger = logging.getLogger("tilelang")
    old_propagate = tilelang_logger.propagate
    tilelang_logger.propagate = True
    try:
        yield
    finally:
        tilelang_logger.propagate = old_propagate


def _hanging_hgcc_run(cmd, *args, **kwargs):
    timeout = kwargs.get("timeout")
    if timeout == 0.25:
        raise subprocess.TimeoutExpired(
            cmd,
            timeout,
            output=b"simulated hgcc stdout",
            stderr=b"simulated hgcc stderr",
        )
    return _REAL_SUBPROCESS_RUN(cmd, *args, **kwargs)


def _make_ppu_compile_probe():
    @T.prim_func
    def add_one(a: T.Tensor((128,), "float32"), b: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128) as _:
            i = T.get_thread_binding(0)
            b[i] = a[i] + 1.0

    return add_one


@tilelang.testing.requires_ppu
def test_jit_compile_reports_timeout_for_hanging_hgcc(monkeypatch, tmp_path, caplog, capture_tilelang_logs):
    import tilelang
    from tilelang.contrib import hgcc
    from tilelang.env import env

    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TILELANG_JIT_DIAGNOSTICS", "1")
    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setenv("PPU_SDK", str(tmp_path / "sdk"))
    monkeypatch.setattr(hgcc, "get_hgcc_version", lambda: "2.3.0-mirror")
    monkeypatch.setattr(hgcc.subprocess, "run", _hanging_hgcc_run)

    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")

    with pytest.raises(RuntimeError) as exc_info:
        tilelang.compile(
            _make_ppu_compile_probe(),
            out_idx=-1,
            target=_detect_ppu_target(),
        )

    message = str(exc_info.value)
    assert "HGCC compilation timed out after 0.25 seconds" in message
    assert "Command:" in message
    assert "Source:" in message
    assert "Target:" in message
    assert "simulated hgcc stdout" in message
    assert "simulated hgcc stderr" in message

    messages = [record.getMessage() for record in caplog.records]
    assert any("TileLang JIT phase start: cache.compile" in message for message in messages)
    assert any("TileLang JIT phase start: lower" in message for message in messages)
    assert any("TileLang JIT phase failed: lower" in message for message in messages)
    assert any("TileLang JIT phase failed: cache.compile" in message for message in messages)


if __name__ == "__main__":
    pytest.main([__file__])
