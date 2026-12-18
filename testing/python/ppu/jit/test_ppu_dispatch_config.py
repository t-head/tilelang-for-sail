import os
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import PassConfigKey, tvm
from tilelang.jit.kernel import JITKernel

pytestmark = pytest.mark.skipif(
    tvm.ffi.get_global_func("target.build.tilelang_ppu", allow_missing=True) is None, reason="PPU codegen required"
)


@T.prim_func
def _add_one(a: T.Tensor((256,), "float32"), b: T.Tensor((256,), "float32")):
    with T.Kernel(2, threads=128) as bx:
        i = bx * 128 + T.get_thread_binding()
        b[i] = a[i] + 1


def _compile(config, arch="ppu_15"):
    return tilelang.compile(_add_one, target={"kind": "ppu", "arch": arch}, execution_backend="tvm_ffi", pass_configs=config)


@pytest.mark.parametrize(
    "arch, key, value",
    [
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 0),
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 9),
        ("ppu_10", PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, True),
    ],
)
def test_invalid_dispatch_config(arch, key, value):
    with pytest.raises(ValueError, match=key.value):
        _compile({key: value}, arch)


@pytest.mark.parametrize(
    "key, value",
    [
        (PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, 2),
        (PassConfigKey.TL_PPU_ONE_BATCH_PER_CE, "false"),
        (PassConfigKey.TL_PPU_TB_PER_CU, True),
    ],
)
def test_dispatch_config_types(key, value):
    with pytest.raises(TypeError, match=key.value):
        _compile({key: value})


def test_dispatch_requires_tvm_ffi():
    with pytest.raises(ValueError, match="execution_backend='tvm_ffi'"):
        JITKernel(
            _add_one,
            target={"kind": "ppu", "arch": "ppu_15"},
            execution_backend="cython",
            pass_configs={PassConfigKey.TL_PPU_TB_PER_CU: 1},
        )


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"tl.ppu.d2d_dispatch_pingpong": False}, (0, 1, 1)),
        ({"tl.ppu.tb_per_cu": 8}, (0, 1, 8)),
        ({"tl.ppu.d2d_dispatch_pingpong": True, "tl.ppu.one_batch_per_ce": False, "tl.ppu.tb_per_cu": 2}, (1, 0, 2)),
    ],
)
def test_dispatch_serialization(options, expected):
    # Compile directly so the device module is available even with a warm disk cache.
    kernel = JITKernel(_add_one, target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi", pass_configs=options)
    pack = tvm.ffi.get_global_func("runtime.ModulePackImportsToTensor")
    (device_module,) = kernel.adapter.rt_mod.imports
    assert device_module.kind == "ppu"
    assert pack(device_module).numpy().tobytes().endswith(bytes((1, *expected)))


def test_concurrent_first_launch_shares_host_module():
    kernel = JITKernel(
        _add_one, target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi", pass_configs={"tl.ppu.tb_per_cu": 2}
    )
    start = threading.Barrier(4, timeout=15)

    def load():
        start.wait()
        return kernel.adapter._get_executable().jit()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(load) for _ in range(4)]
        modules = [future.result() for future in futures]
    assert all(module.same_as(modules[0]) for module in modules)


def _launch_concurrently(kernel):
    device = torch.cuda.current_device()
    start = threading.Barrier(4, timeout=30)

    def launch(index):
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
            a = torch.arange(256, dtype=torch.float32, device="cuda") + index
            b = torch.empty_like(a)
            start.wait()
            for _ in range(2):
                b.zero_()
                kernel(a, b)
                torch.testing.assert_close(b, a + 1)

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        list(pool.map(launch, range(start.parties)))


def _run_dispatch_cases():
    default = _compile({})
    off = _compile({PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: False})
    on = _compile(
        {
            PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True,
            PassConfigKey.TL_PPU_ONE_BATCH_PER_CE: False,
            PassConfigKey.TL_PPU_TB_PER_CU: 2,
        }
    )
    assert default is not off and off is not on and default is not on
    for kernel in (default, off, on):
        _launch_concurrently(kernel)


@tilelang.testing.requires_ppu_compute_version(1, 5)
def test_dispatch_config_is_per_compilation():
    try:
        _run_dispatch_cases()
    except RuntimeError as exc:
        if "requires rebuilding TileLang with PCCL_HOME" in str(exc) or (
            "Cannot load PCCL: libpccl.so.2: cannot open shared object file: No such file or directory" in str(exc)
        ):
            pytest.skip(str(exc))
        raise


@tilelang.testing.requires_ppu_compute_version(1, 5)
def test_dispatch_calls_pccl_once_per_kernel_on_compile_and_cache_hit(tmp_path):
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    pccl = Path(os.environ.get("PCCL_HOME", "/usr/local/pccl"))
    if not (pccl / "include/pccl_device/kernel_dispatch.h").is_file():
        pytest.skip("PCCL device headers required for the dispatch stub")
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{pccl}/include",
            f"-I{sdk}/include",
            f"-I{sdk}/targets/x86_64-linux/include",
            str(Path(__file__).with_name("pccl_dispatch_stub.cc")),
            "-o",
            str(tmp_path / "libpccl.so.2"),
        ],
        check=True,
    )
    # Isolate the loader's process-wide PCCL handle from the real runtime tests.
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(tmp_path), env.get("LD_LIBRARY_PATH"))))
    env["TILELANG_CACHE_DIR"] = str(tmp_path / "cache")
    env["TILELANG_DISABLE_CACHE"] = "0"
    for phase in ("cold", "warm"):
        result = subprocess.run(
            [sys.executable, __file__, phase],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode and "requires rebuilding TileLang with PCCL_HOME" in result.stderr:
            pytest.skip("TileLang built without PCCL dispatch support")
        assert result.returncode == 0, f"{phase} cache: {result.stderr}"
        calls = [line for line in result.stderr.splitlines() if line.startswith("PCCL_DISPATCH ")]
        assert calls == ["PCCL_DISPATCH 0 1 1", "PCCL_DISPATCH 1 0 2"], phase


if __name__ == "__main__":
    if sys.argv[1:] == ["warm"]:
        with patch.object(JITKernel, "_compile_and_create_adapter", side_effect=AssertionError("Expected a disk cache hit")):
            _run_dispatch_cases()
    elif sys.argv[1:] == ["cold"]:
        _run_dispatch_cases()
    else:
        tilelang.testing.main()
